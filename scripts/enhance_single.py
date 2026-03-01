"""
CLIP-Retinex: 基于引导扩散的零样本低照度增强

使用预训练 ImageNet 扩散模型, 通过 CLIP + Retinex 梯度引导采样。

Usage:
  # 使用 ADM 预训练模型 (推荐)
  python scripts/enhance_single.py --input low.png --adm_ckpt 256x256_diffusion_uncond.pt

  # 使用轻量 UNet (demo / 无 ADM 时)
  python scripts/enhance_single.py --input low.png --lightweight

  # 批量增强
  python scripts/enhance_single.py --input_dir data/LOLv1/Test/input/ --adm_ckpt model.pt
"""
import os
import sys
import time
import argparse

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.guided_diffusion import GuidedDiffusionSampler
from models.clip_loss import CLIPSemanticLoss
from losses.retinex_losses import RetinexLoss
from utils.image_utils import load_image, save_image, load_config


def enhance_image(img_tensor, sampler, clip_loss_fn, retinex_loss_fn, config):
    """
    使用引导扩散采样增强单张图像。

    Args:
        img_tensor: [1, 3, H, W] 低光图像 [0,1]
        sampler: GuidedDiffusionSampler
        clip_loss_fn: CLIPSemanticLoss
        retinex_loss_fn: RetinexLoss
        config: dict

    Returns:
        enhanced: [1, 3, H, W]
        intermediates: list of intermediate results
    """
    guidance_cfg = config.get('guidance', {})

    # 自适应 CLIP scale
    base_clip_scale = guidance_cfg.get('clip_scale', 100.0)
    adaptive_scale = clip_loss_fn.get_adaptive_weight(img_tensor)
    clip_scale = base_clip_scale * adaptive_scale

    enhanced, intermediates = sampler.guided_sampling(
        low_img=img_tensor,
        clip_loss_fn=clip_loss_fn,
        retinex_loss_fn=retinex_loss_fn,
        clip_scale=clip_scale,
        retinex_scale=guidance_cfg.get('retinex_scale', 50.0),
        data_scale=guidance_cfg.get('data_scale', 30.0),
        start_ratio=guidance_cfg.get('start_ratio', 0.6),
    )

    return enhanced, intermediates


def main():
    parser = argparse.ArgumentParser(description='CLIP-Retinex Guided Diffusion Enhancement')
    parser.add_argument('--input', type=str, default=None, help='Single input image')
    parser.add_argument('--input_dir', type=str, default=None, help='Batch input directory')
    parser.add_argument('--output', type=str, default='results/', help='Output directory')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--adm_ckpt', type=str, default=None,
                        help='Path to 256x256_diffusion_uncond.pt')
    parser.add_argument('--lightweight', action='store_true',
                        help='Use lightweight UNet instead of ADM')
    parser.add_argument('--device', type=str, default=None)
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[CLIP-Retinex] Device: {device}')

    config = load_config(args.config)
    clip_cfg = config.get('clip', {})
    retinex_cfg = config.get('retinex', {})
    diffusion_cfg = config.get('diffusion', {})

    # === 1. 初始化扩散采样器 ===
    sampler = GuidedDiffusionSampler(
        image_size=diffusion_cfg.get('image_size', 256),
        timesteps=diffusion_cfg.get('timesteps', 1000),
        sampling_steps=diffusion_cfg.get('sampling_steps', 50),
        schedule=diffusion_cfg.get('schedule', 'cosine'),
        device=device,
    )

    if args.adm_ckpt and os.path.exists(args.adm_ckpt):
        sampler.load_pretrained_adm(args.adm_ckpt)
    else:
        if not args.lightweight and args.adm_ckpt:
            print(f'[Warning] ADM checkpoint not found: {args.adm_ckpt}')
        sampler.use_lightweight()

    # === 2. 初始化 CLIP Loss ===
    print('[CLIP-Retinex] Loading CLIP model...')
    clip_loss_fn = CLIPSemanticLoss(
        model_name=clip_cfg.get('model_name', 'ViT-B-32'),
        pretrained=clip_cfg.get('pretrained', 'openai'),
        positive_prompts=clip_cfg.get('prompts', {}).get('positive'),
        negative_prompts=clip_cfg.get('prompts', {}).get('negative'),
        feature_layers=clip_cfg.get('feature_layers', [3, 6, 9, 11]),
        weight_text_image=clip_cfg.get('weight_text_image', 1.0),
        weight_feature=clip_cfg.get('weight_feature', 0.5),
        device=device,
    )

    # === 3. 初始化 Retinex Loss ===
    retinex_loss_fn = RetinexLoss(
        weight_recon=retinex_cfg.get('weight_recon', 5.0),
        weight_smooth=retinex_cfg.get('weight_smooth', 1.5),
        weight_structure=retinex_cfg.get('weight_structure', 1.0),
        weight_exposure=retinex_cfg.get('weight_exposure', 1.0),
        weight_color=retinex_cfg.get('weight_color', 0.5),
        target_exposure=retinex_cfg.get('target_exposure', 0.55),
    )

    os.makedirs(args.output, exist_ok=True)

    # === 4. 收集输入文件 ===
    input_files = []
    if args.input:
        input_files = [args.input]
    elif args.input_dir:
        exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif'}
        input_files = sorted([
            os.path.join(args.input_dir, f)
            for f in os.listdir(args.input_dir)
            if os.path.splitext(f)[1].lower() in exts
        ])
    else:
        parser.error('Please specify --input or --input_dir')

    print(f'[CLIP-Retinex] Processing {len(input_files)} image(s)...\n')

    save_intermediates = config.get('output', {}).get('save_intermediate', False)

    # === 5. 增强 ===
    for idx, fpath in enumerate(input_files, 1):
        fname = os.path.splitext(os.path.basename(fpath))[0]
        print(f'[{idx}/{len(input_files)}] {fname}')

        img_tensor, _ = load_image(fpath, device)
        t0 = time.time()

        enhanced, intermediates = enhance_image(
            img_tensor, sampler, clip_loss_fn, retinex_loss_fn, config
        )

        elapsed = time.time() - t0
        print(f'  Done in {elapsed:.1f}s\n')

        # 保存结果
        save_image(enhanced, os.path.join(args.output, f'{fname}_enhanced.png'))

        # 保存中间结果 (可选)
        if save_intermediates and intermediates:
            inter_dir = os.path.join(args.output, f'{fname}_steps')
            os.makedirs(inter_dir, exist_ok=True)
            for j, inter in enumerate(intermediates):
                save_image(inter, os.path.join(inter_dir, f'step_{j:03d}.png'))

    print(f'[CLIP-Retinex] All done! Results saved to {args.output}')


if __name__ == '__main__':
    main()
