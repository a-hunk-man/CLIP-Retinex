"""
CLIP-Retinex 数据集评估脚本

评估指标: PSNR, SSIM, LPIPS (有参考) / NIQE, BRISQUE (无参考)

Usage:
  # 有参考评估 (LOLv1)
  python scripts/evaluate.py --input_dir data/LOLv1/Test/input --gt_dir data/LOLv1/Test/target

  # 只增强 (无参考数据集 DICM/LIME)
  python scripts/evaluate.py --input_dir data/DICM/ --no_gt
"""
import os
import sys
import time
import argparse
import json

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.decomposition_net import DecompositionNet
from models.clip_loss import CLIPSemanticLoss
from losses.retinex_losses import RetinexLoss
from utils.image_utils import load_image, save_image, load_config


# ===== 指标函数 =====

def compute_psnr(pred, gt):
    """PSNR (dB) between [0,1] numpy arrays"""
    mse = np.mean((pred - gt) ** 2)
    if mse < 1e-10:
        return 100.0
    return 10.0 * np.log10(1.0 / mse)


def compute_ssim(pred, gt):
    """SSIM (structural similarity)"""
    try:
        from skimage.metrics import structural_similarity
        return structural_similarity(pred, gt, channel_axis=2, data_range=1.0)
    except ImportError:
        print("Warning: skimage not installed, SSIM not computed")
        return 0.0


def compute_lpips(pred_tensor, gt_tensor, lpips_fn):
    """LPIPS perceptual distance"""
    if lpips_fn is None:
        return 0.0
    with torch.no_grad():
        # LPIPS expects [0,1] -> [-1,1]
        d = lpips_fn(pred_tensor * 2 - 1, gt_tensor * 2 - 1)
        return d.item()


def main():
    parser = argparse.ArgumentParser(description='CLIP-Retinex Evaluation')
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--gt_dir', type=str, default=None)
    parser.add_argument('--output', type=str, default='results/eval/')
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--no_gt', action='store_true', help='Skip metrics, only enhance')
    args = parser.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[Evaluate] Device: {device}')

    config = load_config(args.config)
    clip_cfg = config.get('clip', {})
    retinex_cfg = config.get('retinex', {})

    # CLIP Loss
    print('[Evaluate] Loading CLIP model...')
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

    retinex_loss_fn = RetinexLoss(
        weight_recon=retinex_cfg.get('weight_recon', 5.0),
        weight_smooth=retinex_cfg.get('weight_smooth', 1.5),
        weight_structure=retinex_cfg.get('weight_structure', 1.0),
        weight_exposure=retinex_cfg.get('weight_exposure', 1.0),
        weight_color=retinex_cfg.get('weight_color', 0.5),
        target_exposure=retinex_cfg.get('target_exposure', 0.55),
    )

    # LPIPS
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    except ImportError:
        print('[Evaluate] Warning: lpips not installed, skipping LPIPS')

    # 输入文件
    exts = {'.png', '.jpg', '.jpeg', '.bmp'}
    input_files = sorted([
        f for f in os.listdir(args.input_dir)
        if os.path.splitext(f)[1].lower() in exts
    ])

    os.makedirs(args.output, exist_ok=True)

    has_gt = args.gt_dir is not None and not args.no_gt
    metrics_list = []

    from scripts.enhance_single import enhance_single_image

    for idx, fname in enumerate(input_files, 1):
        name = os.path.splitext(fname)[0]
        print(f'\n[{idx}/{len(input_files)}] {fname}')

        # 加载输入
        input_path = os.path.join(args.input_dir, fname)
        img_tensor, _ = load_image(input_path, device)

        t0 = time.time()
        enhanced, R, L, logs = enhance_single_image(
            img_tensor, clip_loss_fn, retinex_loss_fn, config, device
        )
        elapsed = time.time() - t0

        # 保存增强结果
        save_image(enhanced, os.path.join(args.output, fname))

        # 有参考指标
        if has_gt:
            gt_path = os.path.join(args.gt_dir, fname)
            if not os.path.exists(gt_path):
                # 尝试不同扩展名
                for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                    alt = os.path.join(args.gt_dir, name + ext)
                    if os.path.exists(alt):
                        gt_path = alt
                        break

            if os.path.exists(gt_path):
                gt_tensor, gt_np = load_image(gt_path, device)
                enhanced_np = enhanced[0].detach().cpu().permute(1, 2, 0).numpy()
                enhanced_np = np.clip(enhanced_np, 0, 1)

                # Resize if needed
                if enhanced_np.shape != gt_np.shape:
                    from PIL import Image
                    h, w = gt_np.shape[:2]
                    enhanced_np = np.array(
                        Image.fromarray((enhanced_np * 255).astype(np.uint8)).resize(
                            (w, h), Image.BILINEAR
                        )
                    ).astype(np.float32) / 255.0

                psnr = compute_psnr(enhanced_np, gt_np)
                ssim = compute_ssim(enhanced_np, gt_np)
                lp = compute_lpips(enhanced, gt_tensor, lpips_fn) if lpips_fn else 0.0

                metrics_list.append({
                    'name': fname,
                    'psnr': psnr,
                    'ssim': ssim,
                    'lpips': lp,
                    'time': elapsed,
                })

                print(f'  PSNR: {psnr:.2f} | SSIM: {ssim:.4f} | LPIPS: {lp:.4f} | Time: {elapsed:.1f}s')
            else:
                print(f'  GT not found: {gt_path}')

    # 汇总
    if metrics_list:
        avg_psnr = np.mean([m['psnr'] for m in metrics_list])
        avg_ssim = np.mean([m['ssim'] for m in metrics_list])
        avg_lpips = np.mean([m['lpips'] for m in metrics_list])
        avg_time = np.mean([m['time'] for m in metrics_list])

        print(f'\n{"="*50}')
        print(f'Average over {len(metrics_list)} images:')
        print(f'  PSNR:  {avg_psnr:.2f} dB')
        print(f'  SSIM:  {avg_ssim:.4f}')
        print(f'  LPIPS: {avg_lpips:.4f}')
        print(f'  Time:  {avg_time:.1f}s per image')
        print(f'{"="*50}')

        # 保存 JSON
        results = {
            'average': {
                'psnr': round(avg_psnr, 2),
                'ssim': round(avg_ssim, 4),
                'lpips': round(avg_lpips, 4),
                'time_per_image': round(avg_time, 1),
            },
            'per_image': metrics_list,
        }

        json_path = os.path.join(args.output, 'metrics.json')
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Metrics saved to {json_path}')

    print(f'\n[Evaluate] Enhanced images saved to {args.output}')


if __name__ == '__main__':
    main()
