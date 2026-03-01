"""
RetinexLoss: Retinex 物理约束损失函数

基于 Retinex 理论: I = R ⊙ L
  - R (Reflectance): 场景固有反射率, 与光照无关
  - L (Illumination): 光照分量, 应空间平滑

损失函数:
  1. Reconstruction:    ‖I - R × L‖₁                  分解一致性
  2. Smoothness:        ‖∇L‖₁                          光照平滑 (TV)
  3. Structure:         ‖∇R - ∇I‖₁                     反射保结构
  4. Exposure Control:  ‖mean(Enhanced) - E₀‖²          曝光水平
  5. Color Constancy:   Σ|mean(R_c) - mean(R_c')|²     色彩平衡

受 Zero-DCE (CVPR'20), RetinexNet (BMVC'18) 启发。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RetinexLoss(nn.Module):
    """
    Retinex 物理约束损失

    Args:
        weight_recon: 重建损失权重
        weight_smooth: 光照平滑权重
        weight_structure: 反射结构保持权重
        weight_exposure: 曝光控制权重
        weight_color: 色彩一致性权重
        target_exposure: 目标平均亮度 (默认 0.55)
    """

    def __init__(self,
                 weight_recon=5.0,
                 weight_smooth=1.5,
                 weight_structure=1.0,
                 weight_exposure=1.0,
                 weight_color=0.5,
                 target_exposure=0.55):
        super().__init__()
        self.w_recon = weight_recon
        self.w_smooth = weight_smooth
        self.w_structure = weight_structure
        self.w_exposure = weight_exposure
        self.w_color = weight_color
        self.target_E = target_exposure

    @staticmethod
    def _gradient(x):
        """
        计算图像梯度 (Sobel 近似)

        Returns:
            grad_x: [B, C, H, W-1] 水平梯度
            grad_y: [B, C, H-1, W] 垂直梯度
        """
        grad_x = x[:, :, :, 1:] - x[:, :, :, :-1]
        grad_y = x[:, :, 1:, :] - x[:, :, :-1, :]
        return grad_x, grad_y

    def reconstruction_loss(self, img, R, L):
        """
        重建损失: I = R × L (Retinex 基本方程)

        ‖I - R × L‖₁

        确保分解后能完美重建原始图像。
        """
        recon = R * L  # L: [B,1,H,W] 广播到 [B,3,H,W]
        return F.l1_loss(recon, img)

    def illumination_smoothness_loss(self, L, img):
        """
        光照平滑损失 (结构感知 TV):

        ‖∇L‖₁ × exp(-λ·|∇I|)

        在输入图像边缘处允许光照不连续, 其他地方强制平滑。
        这比普通 TV 更好, 因为场景边缘处光照确实可以突变。
        """
        # 光照梯度
        L_gx, L_gy = self._gradient(L)

        # 输入图像边缘权重 (边缘处权重降低)
        img_gray = img.mean(dim=1, keepdim=True)
        I_gx, I_gy = self._gradient(img_gray)
        w_x = torch.exp(-10.0 * torch.abs(I_gx))
        w_y = torch.exp(-10.0 * torch.abs(I_gy))

        smooth_x = (torch.abs(L_gx) * w_x).mean()
        smooth_y = (torch.abs(L_gy) * w_y).mean()

        return smooth_x + smooth_y

    def reflectance_structure_loss(self, R, img):
        """
        反射结构保持损失:

        ‖∇R - ∇I‖₁

        反射图应保持原始图像的结构/纹理信息。
        """
        R_gx, R_gy = self._gradient(R)
        I_gx, I_gy = self._gradient(img)

        return F.l1_loss(R_gx, I_gx) + F.l1_loss(R_gy, I_gy)

    def exposure_control_loss(self, enhanced):
        """
        曝光控制损失 (受 Zero-DCE 启发):

        对 16×16 的局部块, 约束平均亮度接近 target_E。

        ‖mean_patch(Y) - E₀‖²

        其中 Y 是增强图的亮度通道。
        """
        # 亮度通道
        Y = enhanced.mean(dim=1, keepdim=True)  # [B, 1, H, W]

        # 16×16 local mean
        kernel_size = 16
        pool = F.avg_pool2d(Y, kernel_size, kernel_size)

        return F.mse_loss(pool, torch.full_like(pool, self.target_E))

    def color_constancy_loss(self, enhanced):
        """
        色彩一致性损失 (受 Zero-DCE 启发):

        防止增强后色偏, 约束 R/G/B 通道均值接近。

        Σ_{c,c'} |mean(E_c) - mean(E_c')|²
        """
        mean_r = enhanced[:, 0, :, :].mean(dim=[1, 2])
        mean_g = enhanced[:, 1, :, :].mean(dim=[1, 2])
        mean_b = enhanced[:, 2, :, :].mean(dim=[1, 2])

        loss = ((mean_r - mean_g) ** 2
                + (mean_r - mean_b) ** 2
                + (mean_g - mean_b) ** 2).mean()

        return loss

    def forward(self, img, R, L, enhanced):
        """
        总 Retinex Loss:

        L_total = w_recon · L_recon
                + w_smooth · L_smooth
                + w_structure · L_structure
                + w_exposure · L_exposure
                + w_color · L_color

        Args:
            img: [B, 3, H, W] 原始低光输入
            R: [B, 3, H, W] 反射图
            L: [B, 1, H, W] 光照图
            enhanced: [B, 3, H, W] 增强结果

        Returns:
            total_loss: scalar
            loss_dict: dict with individual losses
        """
        l_recon = self.reconstruction_loss(img, R, L)
        l_smooth = self.illumination_smoothness_loss(L, img)
        l_struct = self.reflectance_structure_loss(R, img)
        l_exposure = self.exposure_control_loss(enhanced)
        l_color = self.color_constancy_loss(enhanced)

        total = (self.w_recon * l_recon
                 + self.w_smooth * l_smooth
                 + self.w_structure * l_struct
                 + self.w_exposure * l_exposure
                 + self.w_color * l_color)

        return total, {
            'retinex_recon': l_recon.item(),
            'retinex_smooth': l_smooth.item(),
            'retinex_structure': l_struct.item(),
            'retinex_exposure': l_exposure.item(),
            'retinex_color': l_color.item(),
            'retinex_total': total.item(),
        }
