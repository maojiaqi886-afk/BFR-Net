"""
MultiScaleADown V2 - 修复版本

修复问题：
1. ❌ 残差连接位置不当 → ✅ 移除残差或放到下采样后
2. ❌ 深度可分离卷积表达力不足 → ✅ 使用标准卷积
3. ❌ 自适应融合权重学习困难 → ✅ 使用空间注意力
4. ❌ Dropout 位置不当 → ✅ 移到中间层
5. ❌ SE 压缩比过大 → ✅ 降低压缩比或移除
"""

import torch
import torch.nn as nn


class MultiScaleADown_V2(nn.Module):
    """
    Multi-scale Spatial Attention Downsampling V2 (修复版)

    核心改进：
    1. 使用标准卷积（而非深度可分离）
    2. 空间注意力融合（而非全局权重）
    3. 移除不当的残差连接
    4. 优化 Dropout 和 SE 模块

    Args:
        c1 (int): 输入通道数
        c2 (int): 输出通道数（默认与c1相同）
    """

    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2

        # ========== 1. 多尺度特征提取（标准卷积）==========
        # 使用标准卷积，保证跨通道信息交互

        # 3×3 卷积 - 细粒度特征
        self.conv_3x3 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True)
        )

        # 5×5 卷积 - 大尺度特征（用 3×3 + dilation=2 代替）
        self.conv_5x5 = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True)
        )

        # ========== 2. 空间注意力融合 ==========
        # 使用空间注意力，而非全局权重
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Conv2d(c1, 2, kernel_size=1, bias=False),  # 2 个通道对应 2 个尺度
            nn.Softmax(dim=1)  # 在通道维度做 softmax
        )

        # ========== 3. 特征融合 ==========
        self.fusion = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            nn.Dropout2d(0.05)  # 轻量级 dropout，放在中间层
        )

        # ========== 4. ADown（注意力下采样）==========
        self.adown = ADown(c1, c2)

        # ========== 5. 轻量级通道注意力（可选）==========
        # 降低压缩比，从 4:1 改为 2:1
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, max(c2 // 2, 32), 1, bias=False),  # 压缩比 2:1，最小 32
            nn.SiLU(inplace=True),
            nn.Conv2d(max(c2 // 2, 32), c2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征 (B, c1, H, W)

        Returns:
            out: 输出特征 (B, c2, H/2, W/2)
        """
        # Step 1: 多尺度特征提取（标准卷积）
        f3 = self.conv_3x3(x)  # (B, c1, H, W) - 细粒度
        f5 = self.conv_5x5(x)  # (B, c1, H, W) - 大尺度

        # Step 2: 拼接多尺度特征
        multi_scale = torch.cat([f3, f5], dim=1)  # (B, c1*2, H, W)

        # Step 3: 空间注意力加权
        attn_weights = self.spatial_attention(multi_scale)  # (B, 2, H, W)
        w3 = attn_weights[:, 0:1, :, :]  # (B, 1, H, W)
        w5 = attn_weights[:, 1:2, :, :]  # (B, 1, H, W)

        # 加权融合（空间自适应）
        weighted = torch.cat([f3 * w3, f5 * w5], dim=1)  # (B, c1*2, H, W)

        # Step 4: 特征融合
        fused = self.fusion(weighted)  # (B, c1, H, W)

        # Step 5: ADown 下采样
        out = self.adown(fused)  # (B, c2, H/2, W/2)

        # Step 6: SE 通道注意力
        out = out * self.se(out)  # (B, c2, H/2, W/2)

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
    print("Testing MultiScaleADown V2 (修复版)")
    print("=" * 80)

    # 测试不同通道数
    test_cases = [
        (256, 256),
        (512, 512),
    ]

    for c1, c2 in test_cases:
        print(f"\n测试: c1={c1}, c2={c2}")

        module = MultiScaleADown_V2(c1=c1, c2=c2)
        x = torch.randn(2, c1, 80, 80)

        # 前向传播
        out = module(x)

        # 参数量
        params = sum(p.numel() for p in module.parameters())

        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  参数量: {params:,}")

    print("\n" + "=" * 80)
    print("✅ V2 修复版本测试完成！")
    print("=" * 80)
    print("\n🔧 核心改进:")
    print("  1. ✅ 使用标准卷积（跨通道信息交互）")
    print("  2. ✅ 空间注意力融合（空间自适应）")
    print("  3. ✅ 移除不当残差连接")
    print("  4. ✅ Dropout 放在中间层（0.05）")
    print("  5. ✅ SE 压缩比降低（4:1 → 2:1）")
    print("=" * 80)
