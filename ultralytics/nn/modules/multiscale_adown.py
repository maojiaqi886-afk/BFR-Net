"""
MultiScaleADown Module - Multi-scale Spatial Attention Downsampling (Lightweight Version)

替代 WaveletADown_Fixed 的频域分解，使用空域多尺度特征提取

核心思想：
1. 轻量级多尺度卷积（深度可分离卷积）
2. 简化的融合机制
3. ADown 进行内容感知下采样
4. 轻量级通道注意力
"""

import torch
import torch.nn as nn


class MultiScaleADown(nn.Module):
    """
    Multi-scale Spatial Attention Downsampling (Lightweight)

    Args:
        c1 (int): 输入通道数
        c2 (int): 输出通道数（默认与c1相同）
    """

    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2

        # ========== 1. 轻量级多尺度特征提取（深度可分离卷积）==========
        # 使用深度可分离卷积大幅减少参数量

        # 3×3 深度卷积
        self.dw_3x3 = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False)

        # 5×5 深度卷积（用两个3×3代替，减少参数）
        self.dw_5x5 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False),
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False)
        )

        # 1×1 点卷积（融合多尺度特征）
        self.pw = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True)
        )

        # ========== 2. 简化的自适应融合 ==========
        self.fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, 2, 1, bias=False),
            nn.Sigmoid()
        )

        # ========== 3. ADown（注意力下采样）==========
        self.adown = ADown(c1, c2)

        # ========== 4. 轻量级通道注意力（SE模块）==========
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, c2 // 4, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c2 // 4, c2, 1, bias=False),
            nn.Sigmoid()
        )

        # ========== 5. Dropout（正则化）==========
        self.dropout = nn.Dropout2d(0.1)  # 降低 dropout

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征 (B, c1, H, W)

        Returns:
            out: 输出特征 (B, c2, H/2, W/2)
        """
        # Step 1: 多尺度深度卷积
        f3 = self.dw_3x3(x)  # (B, c1, H, W) - 细粒度
        f5 = self.dw_5x5(x)  # (B, c1, H, W) - 大尺度

        # Step 2: 拼接
        multi_scale = torch.cat([f3, f5], dim=1)  # (B, c1*2, H, W)

        # Step 3: 点卷积融合
        fused = self.pw(multi_scale)  # (B, c1, H, W)

        # Step 4: 自适应加权
        weights = self.fusion(fused)  # (B, 2, 1, 1)
        enhanced = weights[:, 0:1] * f3 + weights[:, 1:2] * f5  # (B, c1, H, W)

        # Step 5: 残差连接
        out = x + enhanced  # (B, c1, H, W)

        # Step 6: ADown 下采样
        out = self.adown(out)  # (B, c2, H/2, W/2)

        # Step 7: SE 注意力
        out = out * self.se(out)  # (B, c2, H/2, W/2)

        # Step 8: Dropout
        out = self.dropout(out)

        return out


class ADown(nn.Module):
    """
    Attention-based Downsampling (from YOLO)

    使用注意力机制进行下采样
    """

    def __init__(self, c1, c2):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, self.c, 3, 2, 1, bias=False),
            nn.BatchNorm2d(self.c),
            nn.SiLU(inplace=True)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d(c1, self.c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.c),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.cv1(x)
        x2 = torch.nn.functional.max_pool2d(self.cv2(x), 3, 2, 1)
        return torch.cat([x1, x2], dim=1)


# 测试代码
if __name__ == "__main__":
    print("=" * 80)
    print("Testing MultiScaleADown Module (Lightweight)")
    print("=" * 80)

    # 测试不同通道数
    test_cases = [
        (64, 128),
        (128, 256),
        (256, 512),
    ]

    for c1, c2 in test_cases:
        print(f"\n测试: c1={c1}, c2={c2}")

        module = MultiScaleADown(c1=c1, c2=c2)
        x = torch.randn(2, c1, 80, 80)

        # 前向传播
        out = module(x)

        # 参数量
        params = sum(p.numel() for p in module.parameters())

        # FLOPs 估算（简化）
        flops = params * 80 * 80 * 2  # 粗略估算

        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  参数量: {params:,}")
        print(f"  FLOPs (估算): {flops/1e6:.2f}M")

    print("\n" + "=" * 80)
    print("✅ 轻量级版本测试完成！")
    print("=" * 80)
    print("\n优化要点:")
    print("  1. 使用深度可分离卷积（大幅减少参数）")
    print("  2. 只用2个尺度（3×3 和 5×5）")
    print("  3. 5×5 用两个3×3代替")
    print("  4. 简化融合机制")
    print("  5. 使用轻量级 SE 注意力")
    print("=" * 80)
