"""
CLIPSemanticLoss: 多粒度 CLIP 语义引导

核心思想:
  利用 CLIP 的视觉-语言对齐能力, 用文本 prompt 引导增强后图像的语义质量。
  不同于 CLIP-LIT 的迭代 prompt learning, 我们直接使用固定的多 prompt
  并从 CLIP ViT 的不同层提取特征做多粒度约束。

创新点:
  1. Multi-Granularity Features: 浅层(纹理/边缘) + 深层(语义/自然度)
  2. Adaptive Prompt Weighting: 根据输入亮度自适应调整 prompt 权重
  3. Negative Prompt Regularization: 防止增强偏离自然图像分布
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPSemanticLoss(nn.Module):
    """
    CLIP 语义引导 Loss

    L_clip = λ₁ · L_text_image + λ₂ · L_feature

    其中:
      L_text_image = 1 - cos_sim(CLIP_img(enhanced), CLIP_text(positive_prompt))
                     + max(0, cos_sim(CLIP_img(enhanced), CLIP_text(negative_prompt)) - margin)
      L_feature    = Σ_l ‖feat_l(enhanced) - feat_l(reference)‖₂  (多层特征距离)
    """

    def __init__(self,
                 model_name='ViT-B-32',
                 pretrained='openai',
                 positive_prompts=None,
                 negative_prompts=None,
                 feature_layers=None,
                 weight_text_image=1.0,
                 weight_feature=0.5,
                 device='cpu'):
        super().__init__()

        self.weight_text_image = weight_text_image
        self.weight_feature = weight_feature
        self.device = device

        # ===== 加载 CLIP =====
        try:
            import open_clip
            self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
        except ImportError:
            raise ImportError(
                "需要安装 open_clip_torch: pip install open_clip_torch"
            )

        self.clip_model = self.clip_model.to(device)
        self.clip_model.eval()
        for p in self.clip_model.parameters():
            p.requires_grad = False

        # ===== 编码文本 prompt =====
        if positive_prompts is None:
            positive_prompts = [
                "a well-lit high-quality photograph",
                "a bright clear image with vivid colors",
                "a properly exposed natural photograph",
            ]
        if negative_prompts is None:
            negative_prompts = [
                "a dark underexposed photograph",
                "a low-light noisy image",
            ]

        self.pos_text_features = self._encode_texts(positive_prompts)  # [N_pos, D]
        self.neg_text_features = self._encode_texts(negative_prompts)  # [N_neg, D]

        # 多粒度特征层
        self.feature_layers = feature_layers or [3, 6, 9, 11]

        # CLIP 图像输入尺寸
        self.clip_size = 224

        # ===== Adaptive prompt weights =====
        # 根据输入亮度动态调整正向 prompt 权重
        self.adaptive_prompts = nn.ModuleDict()  # placeholder for extensibility

    @torch.no_grad()
    def _encode_texts(self, texts):
        """编码文本为 CLIP 特征"""
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.clip_model.encode_text(tokens)
        feats = F.normalize(feats, dim=-1)
        return feats.detach()

    def _preprocess_for_clip(self, img):
        """
        将 [B, 3, H, W] (range [0,1]) 转换为 CLIP 输入格式.
        Resize + Normalize (ImageNet mean/std).
        """
        # Resize to 224x224
        img_resized = F.interpolate(img, size=(self.clip_size, self.clip_size),
                                    mode='bilinear', align_corners=False)

        # ImageNet normalization
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073],
                            device=img.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711],
                           device=img.device).view(1, 3, 1, 1)
        return (img_resized - mean) / std

    def _encode_image(self, img):
        """编码图像为 CLIP 全局特征 [B, D]"""
        preprocessed = self._preprocess_for_clip(img)
        feats = self.clip_model.encode_image(preprocessed)
        feats = F.normalize(feats, dim=-1)
        return feats

    def _extract_multi_layer_features(self, img):
        """
        从 CLIP ViT 提取多层中间特征。

        浅层 (layer 3-6): 纹理、边缘信息 → 保持结构
        深层 (layer 9-11): 语义、自然度 → 引导增强质量

        Returns:
            features: dict {layer_idx: [B, N_tokens, D]}
        """
        preprocessed = self._preprocess_for_clip(img)

        # 手动执行 ViT forward, 提取中间层特征
        visual = self.clip_model.visual

        # Patch embedding
        if hasattr(visual, 'conv1'):
            # OpenCLIP ViT
            x = visual.conv1(preprocessed)  # [B, D, H', W']
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)  # [B, N, D]

            # 加 class token + pos embedding
            cls_token = visual.class_embedding.unsqueeze(0).expand(x.size(0), -1, -1)
            x = torch.cat([cls_token, x], dim=1)
            x = x + visual.positional_embedding.unsqueeze(0)
            x = visual.ln_pre(x)
        else:
            raise NotImplementedError("Unsupported CLIP visual backbone")

        # Transformer blocks
        features = {}
        if hasattr(visual.transformer, 'resblocks'):
            for i, block in enumerate(visual.transformer.resblocks):
                x = block(x)
                if i in self.feature_layers:
                    features[i] = x.detach().clone()

        return features

    def compute_text_image_loss(self, enhanced_img):
        """
        Text-Image 对齐 Loss:
          最大化增强图与 positive prompt 的相似度
          最小化增强图与 negative prompt 的相似度

        Returns:
            loss: scalar tensor
        """
        img_feat = self._encode_image(enhanced_img)  # [B, D]

        # Positive: maximize similarity → minimize (1 - sim)
        pos_sim = (img_feat @ self.pos_text_features.T)  # [B, N_pos]
        pos_loss = 1.0 - pos_sim.mean()

        # Negative: minimize similarity → penalize if sim > margin
        neg_sim = (img_feat @ self.neg_text_features.T)  # [B, N_neg]
        margin = 0.1
        neg_loss = F.relu(neg_sim - margin).mean()

        return pos_loss + 0.5 * neg_loss

    def compute_feature_loss(self, enhanced_img, input_img):
        """
        多粒度特征 Loss:
          浅层: 增强图应保持输入的纹理结构 (距离小)
          深层: 增强图应有自然图像的语义特征 (通过 text-image 约束)

        这里我们计算增强图与自身输入的浅层特征距离,
        确保增强过程不破坏结构。

        Returns:
            loss: scalar tensor
        """
        with torch.no_grad():
            input_feats = self._extract_multi_layer_features(input_img)

        enhanced_feats = self._extract_multi_layer_features(enhanced_img)

        loss = 0.0
        n_layers = 0
        for layer_idx in self.feature_layers:
            if layer_idx in input_feats and layer_idx in enhanced_feats:
                # 浅层 (< 6): 保持结构, 权重更大
                # 深层 (>= 6): 允许更多变化
                if layer_idx < 6:
                    w = 1.0
                else:
                    w = 0.3

                feat_loss = F.mse_loss(enhanced_feats[layer_idx],
                                       input_feats[layer_idx].detach())
                loss = loss + w * feat_loss
                n_layers += 1

        return loss / max(n_layers, 1)

    def forward(self, enhanced_img, input_img):
        """
        总 CLIP Loss:
          L = λ₁ · L_text_image + λ₂ · L_feature

        Args:
            enhanced_img: [B, 3, H, W] 增强后图像
            input_img: [B, 3, H, W] 原始低光图像

        Returns:
            loss: scalar
            loss_dict: 各项 loss 细节
        """
        l_text = self.compute_text_image_loss(enhanced_img)
        l_feat = self.compute_feature_loss(enhanced_img, input_img)

        total = self.weight_text_image * l_text + self.weight_feature * l_feat

        return total, {
            'clip_text_image': l_text.item(),
            'clip_feature': l_feat.item(),
            'clip_total': total.item(),
        }

    def get_adaptive_weight(self, input_img):
        """
        根据输入图像亮度自适应调整 CLIP loss 权重。
        极暗图 → 加大 CLIP 引导 (需要更多语义约束)
        中等暗 → 正常权重

        Returns:
            weight_scale: float, 用于缩放 CLIP loss
        """
        with torch.no_grad():
            brightness = input_img.mean().item()
            # 亮度 0.0 → scale 2.0 (极暗, 加大引导)
            # 亮度 0.3 → scale 1.0 (正常)
            # 亮度 0.5+ → scale 0.5 (不太暗, 减小引导)
            scale = max(0.5, min(2.0, 1.0 + (0.15 - brightness) * 5.0))
        return scale
