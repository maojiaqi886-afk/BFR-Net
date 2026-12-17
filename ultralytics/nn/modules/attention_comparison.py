# Ultralytics AGPL-3.0 License
"""Attention controls at exactly the C3k2BFSA intervention point.

SE: reduction=16, average pooling and bias-free two-layer channel MLP.
CBAM: reduction=16, shared average/max channel MLP, then 7x7 spatial gate
    with BN (eps=1e-5, momentum=0.01), following the authors' implementation.
ECA: 1D channel convolution, fixed kernel size 3 (authors' module default).
CoordAttention: reduction=32, minimum bottleneck width 8.

References:
    https://arxiv.org/abs/1709.01507
    https://github.com/Jongchan/attention-module/blob/master/MODELS/cbam.py
    https://github.com/BangguWu/ECANet/blob/master/models/eca_module.py
    https://github.com/houqb/CoordAttention/blob/main/coordatt.py

No extra residual connection is added to these reference attention modules.
The surrounding C3k2, its bottlenecks, concatenation and output convolution
are identical to C3k2BFSA. The attribute name `bfsa` is retained solely to
reuse its forward implementation and preserve all shared state-dict paths.
"""

import torch
from torch import nn

from .block import C3k2, C3k2BFSA

__all__ = ("C3k2SE", "C3k2CBAM", "C3k2ECA", "C3k2CoordAttention")


class SEAttention(nn.Module):
    """Squeeze-and-excitation channel recalibration, reduction 16."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.mlp(self.pool(x).flatten(1))[:, :, None, None]
        return x * weights


class CBAMAttention(nn.Module):
    """Channel-then-spatial CBAM using the authors' average/max variant."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels)
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.BatchNorm2d(1, eps=1e-5, momentum=0.01),
        )

    def forward(self, x):
        channel_weights = (self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))).sigmoid()
        x = x * channel_weights[:, :, None, None]
        descriptor = torch.cat((x.max(dim=1, keepdim=True).values, x.mean(dim=1, keepdim=True)), dim=1)
        return x * self.spatial(descriptor).sigmoid()


class ECAAttention(nn.Module):
    """Efficient channel attention; fixed k=3, no channel reduction."""

    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=(kernel_size - 1) // 2, bias=False)

    def forward(self, x):
        descriptor = self.pool(x).squeeze(-1).transpose(-1, -2)
        weights = self.conv(descriptor).transpose(-1, -2).unsqueeze(-1).sigmoid()
        return x * weights


class CoordinateAttention(nn.Module):
    """Coordinate attention with separate height/width pooling and gates."""

    def __init__(self, channels, reduction=32):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, hidden, 1)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.relu6 = nn.ReLU6(inplace=False)
        self.conv_h = nn.Conv2d(hidden, channels, 1)
        self.conv_w = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        height, width = x.shape[2:]
        along_h = x.mean(dim=3, keepdim=True)
        along_w = x.mean(dim=2, keepdim=True).transpose(2, 3)
        shared = self.bn1(self.conv1(torch.cat((along_h, along_w), dim=2)))
        shared = shared * (self.relu6(shared + 3) / 6)
        along_h, along_w = torch.split(shared, (height, width), dim=2)
        weight_h = self.conv_h(along_h).sigmoid()
        weight_w = self.conv_w(along_w.transpose(2, 3)).sigmoid()
        return x * weight_w * weight_h


class _C3k2Attention(C3k2BFSA):
    """Reuse BFSA's exact insertion/forward path, construct only its replacement."""

    attention_type = None

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        C3k2.__init__(self, c1, c2, n, c3k, e, g, shortcut)
        self.bfsa = self.attention_type(self.c)


class C3k2SE(_C3k2Attention):
    attention_type = SEAttention


class C3k2CBAM(_C3k2Attention):
    attention_type = CBAMAttention


class C3k2ECA(_C3k2Attention):
    attention_type = ECAAttention


class C3k2CoordAttention(_C3k2Attention):
    attention_type = CoordinateAttention
