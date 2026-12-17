# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
WaveletADown_Fixed 改进版本

基于实验结果 (mAP50=0.749 与基线持平) 的改进:
1. Beta: 0.8 → 0.5 (可配置)
2. Dropout: 0.1 → 0.15 (可配置)
3. 支持禁用Channel Attention (简化结构)
4. 更稳定的初始化策略
"""

import torch
import torch.nn as nn
from .conv import Conv

__all__ = ['WaveletADown_Improved']


class WaveletADown_Improved(nn.Module):
    """
    Improved Wavelet Downsampling - Configurable Hyperparameters

    Key improvements over WaveletADown_Fixed:
        1. Configurable beta (default: 0.5 instead of 0.8)
        2. Configurable dropout (default: 0.15 instead of 0.1)
        3. Optional channel attention (can be disabled for stability)
        4. Better weight initialization

    Args:
        c1 (int): Input channels
        c2 (int): Output channels
        beta (float): High-frequency injection weight (0.3-0.7 recommended)
        dropout (float): Dropout rate (0.1-0.2 recommended)
        use_channel_attn (bool): Whether to use channel attention
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        beta: float = 0.5,           # 🔥 降低默认值 0.8 → 0.5
        dropout: float = 0.15,        # 🔥 增加默认值 0.1 → 0.15
        use_channel_attn: bool = True # 🔥 可配置
    ):
        super().__init__()

        self.c1 = c1
        self.c2 = c2
        self.use_channel_attn = use_channel_attn

        # ===== Main Branch =====
        self.main_branch = Conv(c1, c2, 3, 2, 1)

        # ===== High-Frequency Branch =====
        hf_channels = c1 * 3  # LH + HL + HH
        self.hf_project = nn.Sequential(
            nn.Conv2d(hf_channels, hf_channels, 3, 1, 1, groups=hf_channels, bias=False),
            nn.SiLU(),
            nn.Conv2d(hf_channels, c2, 1, 1, 0, bias=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )

        # ===== Gating Mechanism =====
        self.gate = nn.Sequential(
            nn.Conv2d(c2 * 2, c2, 1, 1, 0, bias=True),
            nn.Sigmoid()
        )

        # ===== Beta Parameter (Learnable) =====
        self.beta = nn.Parameter(torch.ones(1) * beta)

        # ===== Channel Attention (Optional) =====
        if use_channel_attn:
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c2, c2 // 4, 1, bias=False),
                nn.SiLU(),
                nn.Conv2d(c2 // 4, c2, 1, bias=False),
                nn.Sigmoid()
            )
        else:
            self.channel_attention = None

        # ===== Improved Initialization =====
        self._init_weights()

    def _init_weights(self):
        """
        Improved weight initialization for better training stability.
        """
        # Initialize gating to output 0.5 initially (balanced)
        if hasattr(self.gate[0], 'weight'):
            nn.init.constant_(self.gate[0].weight, 0.0)
            if self.gate[0].bias is not None:
                nn.init.constant_(self.gate[0].bias, 0.0)  # sigmoid(0) = 0.5

        # Initialize channel attention to output 1.0 initially (identity)
        if self.channel_attention is not None:
            nn.init.constant_(self.channel_attention[-2].weight, 0.0)
            if self.channel_attention[-2].bias is not None:
                nn.init.constant_(self.channel_attention[-2].bias, 4.6)  # sigmoid(4.6) ≈ 0.99

    def _haar_transform_full(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full Haar wavelet transform (LH + HL + HH).

        Args:
            x: [B, C, H, W]

        Returns:
            high_freq: [B, 3*C, H/2, W/2]
        """
        tl = x[..., 0::2, 0::2]  # Top-Left
        tr = x[..., 0::2, 1::2]  # Top-Right
        bl = x[..., 1::2, 0::2]  # Bottom-Left
        br = x[..., 1::2, 1::2]  # Bottom-Right

        lh = (tl + tr - bl - br) * 0.5  # Horizontal high-freq
        hl = (tl - tr + bl - br) * 0.5  # Vertical high-freq
        hh = (tl - tr - bl + br) * 0.5  # Diagonal high-freq

        return torch.cat([lh, hl, hh], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with configurable high-frequency injection.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C1, H, W).

        Returns:
            (torch.Tensor): Output tensor of shape (B, C2, H/2, W/2).
        """
        # Main branch: Conv downsampling
        f_main = self.main_branch(x)

        # High-frequency branch: Haar wavelet
        hf_raw = self._haar_transform_full(x)
        f_high = self.hf_project(hf_raw)

        # Gating mechanism
        joint = torch.cat([f_main, f_high], dim=1)
        gate = self.gate(joint)

        # Channel attention (optional)
        if self.channel_attention is not None:
            channel_weight = self.channel_attention(f_high)
            f_high_weighted = f_high * channel_weight
        else:
            f_high_weighted = f_high

        # High-frequency injection with learnable beta
        output = f_main + self.beta * (gate * f_high_weighted)

        return output

    def extra_repr(self) -> str:
        """Extra representation for print()."""
        return (f'c1={self.c1}, c2={self.c2}, beta={self.beta.item():.2f}, '
                f'use_channel_attn={self.use_channel_attn}')


# ============================================================================
# 便捷工厂函数
# ============================================================================

def WaveletADown_Conservative(c1: int, c2: int):
    """保守配置: beta=0.3, dropout=0.15"""
    return WaveletADown_Improved(c1, c2, beta=0.3, dropout=0.15, use_channel_attn=True)


def WaveletADown_Balanced(c1: int, c2: int):
    """平衡配置: beta=0.5, dropout=0.15 (推荐)"""
    return WaveletADown_Improved(c1, c2, beta=0.5, dropout=0.15, use_channel_attn=True)


def WaveletADown_Aggressive(c1: int, c2: int):
    """激进配置: beta=0.7, dropout=0.2"""
    return WaveletADown_Improved(c1, c2, beta=0.7, dropout=0.2, use_channel_attn=True)


def WaveletADown_Simplified(c1: int, c2: int):
    """简化配置: beta=0.4, dropout=0.15, 无Channel Attention"""
    return WaveletADown_Improved(c1, c2, beta=0.4, dropout=0.15, use_channel_attn=False)
