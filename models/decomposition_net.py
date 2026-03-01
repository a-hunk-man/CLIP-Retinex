"""
DecompositionNet: 轻量 Retinex 分解网络

输入: [B, 3, H, W] 低光图像
输出:
  - R: [B, 3, H, W] 反射图 (reflectance), 范围 [0, 1]
  - L: [B, 1, H, W] 光照图 (illumination), 范围 [0, 1]

设计思路:
  - 极轻量 (~15K 参数), 因为 TTO 需要快速收敛
  - Skip connection 保结构
  - R 和 L 分支共享浅层特征, 各自独立输出
"""
import torch
import torch.nn as nn


class DecompositionNet(nn.Module):
    """
    Retinex 分解网络: I → (R, L)

    Retinex 理论: I = R ⊙ L
      R (reflectance): 场景固有反射率, 与光照无关
      L (illumination): 光照分量, 空间平滑

    Args:
        in_channels: 输入通道 (默认 3 = RGB)
        hidden_channels: 中间特征维度
        num_layers: 卷积层数
    """

    def __init__(self, in_channels=3, hidden_channels=32, num_layers=6):
        super().__init__()

        # 共享特征提取器
        shared = [nn.Conv2d(in_channels, hidden_channels, 3, 1, 1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            shared.append(nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1))
            shared.append(nn.ReLU(inplace=True))
        self.shared = nn.Sequential(*shared)

        # 反射图 R head: 3 通道输出, sigmoid
        self.R_head = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 3, 1),
            nn.Sigmoid(),
        )

        # 光照图 L head: 1 通道输出, sigmoid
        self.L_head = nn.Sequential(
            nn.Conv2d(hidden_channels + in_channels, hidden_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self):
        """初始化: 偏向 identity 分解 (R ≈ I, L ≈ 1)"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # L head 最后一层偏置初始化为正数, 使 L ≈ sigmoid(2) ≈ 0.88
        # 这让初始增强接近输入, 更容易优化
        nn.init.zeros_(self.L_head[-2].weight)
        nn.init.constant_(self.L_head[-2].bias, 2.0)

    def forward(self, img):
        """
        Args:
            img: [B, 3, H, W] 输入低光图像, 值域 [0, 1]

        Returns:
            R: [B, 3, H, W] 反射图
            L: [B, 1, H, W] 光照图
        """
        fea = self.shared(img)

        # Skip connection: concat 原始输入
        fea_cat = torch.cat([fea, img], dim=1)

        R = self.R_head(fea_cat)
        L = self.L_head(fea_cat)

        return R, L

    def enhance(self, img, gamma=1.0):
        """
        增强图像:
          Enhanced = R × L_adjusted
          L_adjusted = L ^ (1/gamma) (gamma > 1 提亮)

        Args:
            img: [B, 3, H, W]
            gamma: 光照调节因子

        Returns:
            enhanced: [B, 3, H, W]
            R: [B, 3, H, W]
            L: [B, 1, H, W]
        """
        R, L = self.forward(img)

        if gamma != 1.0:
            L_adjusted = torch.pow(L + 1e-6, 1.0 / gamma)
        else:
            # 直接用目标亮度做增强: enhanced = R
            # 因为理想情况下 R 就是无光照影响的反射率
            L_adjusted = torch.ones_like(L)

        enhanced = torch.clamp(R * L_adjusted, 0, 1)
        return enhanced, R, L
