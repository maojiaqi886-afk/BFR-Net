"""
Cantaloupe-Pest Detection Paper Implementation
核心算子复现：EMA、ECA、ARBlock、C3k2-B
参考论文第 2.2.1 节和 2.2.4 节
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------
# 1. EMA Attention Mechanism (参考论文 Figure 5)
# ---------------------------------------------------------
class EMA(nn.Module):
    """Efficient Multi-Scale Attention"""
    def __init__(self, channels, factor=8):
        super(EMA, self).__init__()
        self.groups = factor
        assert channels // self.groups > 0
        self.softmax = nn.Softmax(-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(channels // self.groups, channels // self.groups)
        self.conv1x1 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(channels // self.groups, channels // self.groups, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        b, c, h, w = x.size()
        group_x = x.reshape(b * self.groups, -1, h, w)  # b*g, c//g, h, w
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())
        x2 = self.conv3x3(group_x)
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, c // self.groups, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, c // self.groups, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        return (group_x * weights.sigmoid()).reshape(b, c, h, w)


# ---------------------------------------------------------
# 2. ECA Attention Mechanism
# ---------------------------------------------------------
class ECA(nn.Module):
    """Efficient Channel Attention"""
    def __init__(self, c, k_size=3):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution (DW + PW)."""
    def __init__(self, c1, c2, k=3, s=1, p=1, d=1, act=True):
        super().__init__()
        self.dw = nn.Conv2d(c1, c1, kernel_size=k, stride=s, padding=p, dilation=d, groups=c1, bias=False)
        self.pw = nn.Conv2d(c1, c2, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


# ---------------------------------------------------------
# 3. ARBlock (Adaptive Residual Block - 参考论文公式 8)
# ---------------------------------------------------------
class ARBlock(nn.Module):
    """Adaptive Residual Block with multi-scale dilated convolutions"""
    def __init__(self, c1, c2):
        super().__init__()
        # Depthwise separable conv base
        self.dsc_base = DepthwiseSeparableConv(c1, c2, k=3, s=1, p=1, d=1, act=True)

        # Parallel branches with different dilations
        c1_ = c2 // 3
        c2_ = c2 // 3
        c3_ = c2 - c1_ - c2_
        self.split_sizes = (c1_, c2_, c3_)

        # 每个分支先按通道切分，再做 depthwise dilated conv，确保 groups 整除
        self.dsc_d1 = DepthwiseSeparableConv(c1_, c1_, k=3, s=1, p=1, d=1, act=False)
        self.dsc_d3 = DepthwiseSeparableConv(c2_, c2_, k=3, s=1, p=3, d=3, act=False)
        self.dsc_d5 = DepthwiseSeparableConv(c3_, c3_, k=3, s=1, p=5, d=5, act=False)

        self.bn = nn.BatchNorm2d(c2)
        self.eca = ECA(c2)

        # Adaptive Gate (公式 8)
        self.gate = nn.Sequential(
            nn.Conv2d(c1, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        residual = x
        x_base = self.dsc_base(x)

        x_b1, x_b2, x_b3 = torch.split(x_base, self.split_sizes, dim=1)
        x_d1 = self.dsc_d1(x_b1)
        x_d3 = self.dsc_d3(x_b2)
        x_d5 = self.dsc_d5(x_b3)

        x_cat = torch.cat([x_d1, x_d3, x_d5], dim=1)
        x_conv = self.eca(self.bn(x_cat))

        g = self.gate(residual)
        # 公式 8: x_out = g * x_conv + (1 - g) * residual
        x_out = g * x_conv + (1 - g) * residual
        return x_out


# ---------------------------------------------------------
# 4. C3k2_B (改进后的 C3k2 模块)
# ---------------------------------------------------------
class C3k2_B(nn.Module):
    """Improved C3k2 module with ARBlock"""
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Conv2d(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1)
        self.m = nn.Sequential(*(ARBlock(c_, c_) for _ in range(n)))
        self.cv3 = nn.Conv2d(2 * c_, c2, 1)

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))
