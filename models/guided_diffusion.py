"""
Guided Diffusion Sampler for Zero-Shot Low-Light Image Enhancement

使用预训练的 ImageNet 无条件扩散模型 (ADM) 作为图像先验,
通过 CLIP + Retinex 梯度引导采样过程生成增强图像。

核心流程:
  1. 将低光图加噪到 t 步 (forward process)
  2. 反向采样, 每步计算 x_0 预测
  3. 用 CLIP loss + Retinex loss 对 x_0 预测求梯度
  4. 梯度引导修正采样方向

预训练模型: OpenAI guided-diffusion ADM (256x256 unconditional)
  下载: https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt

兼容: 如果无法下载 ADM, 自带一个轻量 UNet 用于 demo。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================================
#  Noise Schedule (DDPM)
# ==================================================================

def linear_beta_schedule(timesteps, beta_start=0.0001, beta_end=0.02):
    """标准 linear beta schedule"""
    return torch.linspace(beta_start, beta_end, timesteps)


def cosine_beta_schedule(timesteps, s=0.008):
    """Improved cosine schedule (Nichol & Dhariwal 2021)"""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


# ==================================================================
#  Lightweight UNet (fallback when ADM not available)
# ==================================================================

class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, t):
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        return self.mlp(emb)


class ResBlock(nn.Module):
    """残差块 with time conditioning"""
    def __init__(self, ch, time_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, 1, 1),
        )
        self.time_proj = nn.Linear(time_dim, ch)

    def forward(self, x, t_emb):
        h = self.net[0](x)
        h = self.net[1](h)
        h = self.net[2](h)
        # inject time
        h = h + self.time_proj(t_emb)[:, :, None, None]
        h = self.net[3](h)
        h = self.net[4](h)
        h = self.net[5](h)
        return x + h


class LightweightUNet(nn.Module):
    """
    轻量 UNet 用于 demo (当没有预训练 ADM 时)。
    真实使用请用 OpenAI ADM 256x256。

    ~2M params, 预测噪声 epsilon。
    """
    def __init__(self, in_ch=3, base_ch=64, time_dim=128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)

        # Encoder
        self.enc1 = nn.Conv2d(in_ch, base_ch, 3, 1, 1)
        self.res1 = ResBlock(base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1)

        self.res2 = ResBlock(base_ch * 2, time_dim)
        self.down2 = nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1)

        # Bottleneck
        self.mid = ResBlock(base_ch * 4, time_dim)

        # Decoder
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1)
        self.res3 = ResBlock(base_ch * 4, time_dim)  # concat skip

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, 4, 2, 1)
        self.res4 = ResBlock(base_ch * 2, time_dim)  # concat skip

        self.out = nn.Conv2d(base_ch, in_ch, 1)

    def forward(self, x, t):
        """
        x: [B, 3, H, W] noisy image
        t: [B] timestep
        returns: [B, 3, H, W] predicted noise
        """
        t_emb = self.time_embed(t)

        # Encoder
        h1 = self.enc1(x)
        h1 = self.res1(h1, t_emb)

        h2 = self.down1(h1)
        h2 = self.res2(h2, t_emb)

        h3 = self.down2(h2)
        h3 = self.mid(h3, t_emb)

        # Decoder
        h = self.up2(h3)
        h = torch.cat([h, h2], dim=1)
        h = self.res3(h, t_emb)

        h = self.up1(h)
        # handle size mismatch from downsampling
        if h.shape != h1.shape:
            h = F.interpolate(h, size=h1.shape[2:], mode='bilinear', align_corners=False)
        h = torch.cat([h, h1], dim=1)
        h = self.res4(h, t_emb)

        return self.out(h)


# ==================================================================
#  Guided Diffusion Sampler
# ==================================================================

class GuidedDiffusionSampler(nn.Module):
    """
    三重引导扩散采样器:
      ① CLIP 语义引导: 增强图应接近 "well-lit" 语义
      ② Retinex 物理引导: 增强图应满足 I = R × L
      ③ 数据一致性引导: 增强图应保持输入的结构

    支持两种扩散模型:
      - 预训练 ADM (256x256, ~500M params) — 论文所用
      - 轻量 UNet (~2M params) — demo / 快速实验
    """

    def __init__(self,
                 image_size=256,
                 timesteps=1000,
                 sampling_steps=50,
                 schedule='cosine',
                 device='cpu'):
        super().__init__()
        self.image_size = image_size
        self.num_timesteps = timesteps
        self.sampling_steps = sampling_steps
        self.device = device

        # Noise schedule
        if schedule == 'cosine':
            betas = cosine_beta_schedule(timesteps)
        else:
            betas = linear_beta_schedule(timesteps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1.0 / alphas_cumprod - 1))

        # Posterior
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_mean_coef1',
                             betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod))

        # Denoise model (set externally or use lightweight)
        self.denoise_model = None

    def load_pretrained_adm(self, ckpt_path):
        """
        加载预训练 ADM (OpenAI guided-diffusion 256x256 unconditional)。

        下载链接:
          https://openaipublic.blob.core.windows.net/diffusion/jul-2021/256x256_diffusion_uncond.pt

        需要安装 guided-diffusion:
          pip install git+https://github.com/openai/guided-diffusion.git
        """
        try:
            from guided_diffusion.script_util import (
                create_model_and_diffusion,
                model_and_diffusion_defaults,
            )

            defaults = model_and_diffusion_defaults()
            defaults.update({
                'image_size': 256,
                'num_channels': 256,
                'num_res_blocks': 2,
                'num_heads': 4,
                'num_heads_upsample': -1,
                'attention_resolutions': '32,16,8',
                'use_scale_shift_norm': True,
                'dropout': 0.0,
                'resblock_updown': True,
                'use_fp16': False,
                'learn_sigma': True,
                'diffusion_steps': 1000,
                'noise_schedule': 'linear',
                'timestep_respacing': str(self.sampling_steps),
            })

            model, diffusion = create_model_and_diffusion(**defaults)
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
            model.eval().to(self.device)

            self.denoise_model = model
            self._adm_diffusion = diffusion
            self._use_adm = True
            print(f'[GuidedDiffusion] Loaded ADM from {ckpt_path}')

        except (ImportError, FileNotFoundError) as e:
            print(f'[GuidedDiffusion] Cannot load ADM: {e}')
            print('[GuidedDiffusion] Falling back to lightweight UNet')
            self._use_adm = False
            self.use_lightweight()

    def use_lightweight(self):
        """使用轻量 UNet (demo/debug)"""
        self.denoise_model = LightweightUNet(
            in_ch=3, base_ch=64, time_dim=128
        ).to(self.device)
        self._use_adm = False
        print('[GuidedDiffusion] Using lightweight UNet (demo mode)')

    def q_sample(self, x_0, t, noise=None):
        """前向加噪: q(x_t | x_0)"""
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_alpha * x_0 + sqrt_one_minus * noise

    def predict_x0_from_noise(self, x_t, t, noise_pred):
        """从预测噪声还原 x_0"""
        sqrt_recip = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_recipm1 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_recip * x_t - sqrt_recipm1 * noise_pred

    def posterior_mean(self, x_0, x_t, t):
        """后验均值: q(x_{t-1} | x_t, x_0)"""
        coef1 = self.posterior_mean_coef1[t].view(-1, 1, 1, 1)
        coef2 = self.posterior_mean_coef2[t].view(-1, 1, 1, 1)
        return coef1 * x_0 + coef2 * x_t

    @torch.no_grad()
    def _denoise_step(self, x_t, t_tensor):
        """调用去噪网络预测噪声"""
        if hasattr(self, '_use_adm') and self._use_adm:
            # ADM 模型预测 [noise, variance]
            out = self.denoise_model(x_t, t_tensor)
            if out.shape[1] == 6:  # learned sigma
                noise_pred = out[:, :3]
            else:
                noise_pred = out
        else:
            # 轻量 UNet
            noise_pred = self.denoise_model(x_t, t_tensor)
        return noise_pred

    def guided_sampling(self,
                        low_img,
                        clip_loss_fn,
                        retinex_loss_fn=None,
                        clip_scale=100.0,
                        retinex_scale=50.0,
                        data_scale=30.0,
                        start_ratio=0.6):
        """
        三重引导扩散采样: 从低光图出发, 引导采样增强图。

        流程:
          1. 将低光图加噪到 t_start (不是完全从噪声开始, 保持结构)
          2. 反向采样, 每步计算三种引导梯度
          3. 梯度修正采样方向

        Args:
            low_img: [1, 3, H, W] 低光图 (range [0, 1])
            clip_loss_fn: CLIPSemanticLoss 实例
            retinex_loss_fn: RetinexLoss 实例 (可选)
            clip_scale: CLIP 引导强度
            retinex_scale: Retinex 引导强度
            data_scale: 数据一致性引导强度
            start_ratio: 加噪起始比例 (0.6 = 从 60% 噪声开始)

        Returns:
            enhanced: [1, 3, H, W]
            intermediates: 中间结果 list
        """
        B = low_img.size(0)
        device = low_img.device

        # Resize to model input size
        orig_h, orig_w = low_img.shape[2:]
        if orig_h != self.image_size or orig_w != self.image_size:
            low_resized = F.interpolate(low_img, size=(self.image_size, self.image_size),
                                        mode='bilinear', align_corners=False)
        else:
            low_resized = low_img

        # 将低光图 [0,1] 映射到 [-1,1] (diffusion 模型的输入空间)
        x_0_low = low_resized * 2.0 - 1.0

        # === 从低光图加噪到 t_start ===
        # 不从纯噪声开始, 而是从中间开始, 保留输入结构
        t_start = int(self.num_timesteps * start_ratio)

        # 构建采样时间步 (均匀间隔子集)
        total_steps = self.sampling_steps
        step_indices = torch.linspace(t_start, 0, total_steps, dtype=torch.long, device=device)
        step_indices = step_indices.clamp(0, self.num_timesteps - 1)

        # 加噪到 t_start
        noise = torch.randn_like(x_0_low)
        t_start_tensor = torch.full((B,), t_start, device=device, dtype=torch.long)
        x_t = self.q_sample(x_0_low, t_start_tensor, noise)

        intermediates = []

        for i, t_idx in enumerate(step_indices):
            t_tensor = t_idx.unsqueeze(0).expand(B)

            # 1. 预测噪声 + x_0
            with torch.no_grad():
                noise_pred = self._denoise_step(x_t, t_tensor)

            x_0_pred = self.predict_x0_from_noise(x_t, t_tensor, noise_pred)
            x_0_pred_clipped = torch.clamp(x_0_pred, -1, 1)

            # 2. 转换到 [0,1] 用于计算引导 loss
            x_0_img = (x_0_pred_clipped + 1.0) / 2.0  # [0, 1]

            # 3. 计算三重引导梯度
            x_t_grad = x_t.detach().requires_grad_(True)

            # 重新做预测 (with grad)
            noise_pred_g = self._denoise_step(x_t_grad, t_tensor)
            x_0_g = self.predict_x0_from_noise(x_t_grad, t_tensor, noise_pred_g)
            x_0_g_img = torch.clamp((x_0_g + 1.0) / 2.0, 0, 1)

            total_guidance = torch.tensor(0.0, device=device)

            # ① CLIP 语义引导
            if clip_loss_fn is not None and clip_scale > 0:
                clip_loss, _ = clip_loss_fn(x_0_g_img, low_resized)
                total_guidance = total_guidance + clip_scale * clip_loss

            # ② Retinex 物理引导
            if retinex_loss_fn is not None and retinex_scale > 0:
                # 简化: 直接用曝光 + 色彩约束
                l_exposure = retinex_loss_fn.exposure_control_loss(x_0_g_img)
                l_color = retinex_loss_fn.color_constancy_loss(x_0_g_img)
                retinex_loss = l_exposure + 0.5 * l_color
                total_guidance = total_guidance + retinex_scale * retinex_loss

            # ③ 数据一致性引导 (保持与输入结构一致)
            if data_scale > 0:
                # 结构相似: 低频一致性
                low_freq_pred = F.avg_pool2d(x_0_g_img, 16, 16)
                low_freq_input = F.avg_pool2d(low_resized, 16, 16)
                # 我们不要求亮度一致 (那就不增强了), 只要结构一致
                # 用归一化的结构比较
                data_loss = F.mse_loss(
                    F.normalize(low_freq_pred.flatten(1), dim=1),
                    F.normalize(low_freq_input.flatten(1), dim=1)
                )
                total_guidance = total_guidance + data_scale * data_loss

            # 计算梯度
            if total_guidance.requires_grad:
                grad = torch.autograd.grad(total_guidance, x_t_grad)[0]
            else:
                grad = torch.zeros_like(x_t)

            # 4. 引导采样步
            mean = self.posterior_mean(x_0_pred_clipped, x_t, t_tensor)
            mean = mean - grad  # 梯度引导

            # 添加噪声 (除了最后一步)
            if t_idx > 0:
                var = self.posterior_variance[t_tensor].view(-1, 1, 1, 1)
                noise = torch.randn_like(x_t)
                x_t = mean + torch.sqrt(var) * noise
            else:
                x_t = mean

            # 记录中间结果 (每10步)
            if i % max(1, total_steps // 5) == 0 or i == len(step_indices) - 1:
                intermediates.append(
                    torch.clamp((x_t + 1.0) / 2.0, 0, 1).detach()
                )

                if i % max(1, total_steps // 5) == 0:
                    print(f"  Sampling step {i+1}/{total_steps} | "
                          f"t={t_idx.item()} | guidance={total_guidance.item():.4f}")

        # 最终结果: [-1,1] → [0,1]
        enhanced = torch.clamp((x_t + 1.0) / 2.0, 0, 1)

        # Resize back to original
        if orig_h != self.image_size or orig_w != self.image_size:
            enhanced = F.interpolate(enhanced, size=(orig_h, orig_w),
                                     mode='bilinear', align_corners=False)

        return enhanced, intermediates
