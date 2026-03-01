"""
图像 I/O 和预处理工具
"""
import os
import numpy as np
import torch
from PIL import Image


def load_image(path, device='cpu'):
    """
    加载图像为 [1, 3, H, W] tensor (float32, range [0,1])

    Args:
        path: 图像路径
        device: 'cpu' or 'cuda'

    Returns:
        tensor: [1, 3, H, W]
        np_img: [H, W, 3] numpy array (for visualization)
    """
    img = Image.open(path).convert('RGB')
    np_img = np.array(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np_img).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor, np_img


def save_image(tensor, path):
    """
    保存 [1, 3, H, W] 或 [1, 1, H, W] tensor 为图像文件。

    Args:
        tensor: [1, C, H, W] or [C, H, W] tensor, range [0,1]
        path: 输出路径
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    if tensor.dim() == 4:
        tensor = tensor[0]  # remove batch

    tensor = tensor.detach().cpu().clamp(0, 1)

    if tensor.size(0) == 1:
        # 灰度图 → 3 通道
        tensor = tensor.repeat(3, 1, 1)

    np_img = (tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    Image.fromarray(np_img).save(path)


def load_config(config_path):
    """加载 YAML 配置"""
    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)
