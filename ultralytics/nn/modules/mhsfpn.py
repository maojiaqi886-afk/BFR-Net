"""
MHSFPN Modules: Multi-scale High-frequency Spatial-aware Feature Pyramid Network

包含两个核心模块：
1. MHFP (Multi-scale High-Frequency Perception): 多尺度高频感知模块
2. DSDP (Dynamic Spatial Dependency): 动态空间依赖感知模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MHFP(nn.Module):
    """
    Multi-scale High-Frequency Perception Module

    多尺度高频感知模块，用于增强微小目标的边缘和纹理特征。

    核心思想：
    1. 多尺度高频提取：使用3x3, 5x5, 7x7三种尺度的高通滤波
    2. 自适应融合：学习不同尺度高频特征的最优权重
    3. 双重注意力：通道注意力 + 空间注意力
    4. 残差连接：保留原始特征

    Args:
        c1 (int): 输入通道数
        c2 (int): 输出通道数（默认与c1相同）
        reduction (int): 通道注意力的压缩比，默认16
    """

    def __init__(self, c1, c2=None, reduction=16):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2

        # ========== 1. 多尺度高频提取 ==========
        # 使用深度可分离卷积学习高频特征（初始化为拉普拉斯算子）
        self.high_pass_3x3 = nn.Conv2d(c1, c1, kernel_size=3, padding=1, groups=c1, bias=False)
        self.high_pass_5x5 = nn.Conv2d(c1, c1, kernel_size=5, padding=2, groups=c1, bias=False)
        self.high_pass_7x7 = nn.Conv2d(c1, c1, kernel_size=7, padding=3, groups=c1, bias=False)

        # 初始化为拉普拉斯算子（边缘检测）
        self._init_high_pass_filters()

        # ========== 2. 多尺度自适应融合 ==========
        # 学习三个尺度的融合权重
        self.scale_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1 * 3, c1 // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // 4, 3, 1),
            nn.Softmax(dim=1)
        )

        # ========== 3. 通道注意力 (GAP + GMP) ==========
        mid_channels = max(c1 // reduction, 8)
        self.channel_attention = nn.Sequential(
            nn.Conv2d(c1 * 2, mid_channels, 1),  # GAP + GMP 拼接后压缩
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, c1, 1),
            nn.Sigmoid()
        )

        # ========== 4. 空间注意力 ==========
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # ========== 5. 输出投影 ==========
        if c1 != c2:
            self.proj = nn.Conv2d(c1, c2, 1)
        else:
            self.proj = nn.Identity()

    def _init_high_pass_filters(self):
        """初始化高通滤波器为拉普拉斯算子"""
        # 3x3 拉普拉斯核
        laplacian_3x3 = torch.tensor([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ], dtype=torch.float32) / 4.0

        # 5x5 拉普拉斯核（扩展版）
        laplacian_5x5 = torch.tensor([
            [0, 0, -1, 0, 0],
            [0, -1, -2, -1, 0],
            [-1, -2, 16, -2, -1],
            [0, -1, -2, -1, 0],
            [0, 0, -1, 0, 0]
        ], dtype=torch.float32) / 16.0

        # 7x7 拉普拉斯核（扩展版）
        laplacian_7x7 = torch.zeros(7, 7, dtype=torch.float32)
        laplacian_7x7[3, 3] = 36
        laplacian_7x7[2:5, 3] = -4
        laplacian_7x7[3, 2:5] = -4
        laplacian_7x7[1:6, 3] = -1
        laplacian_7x7[3, 1:6] = -1
        laplacian_7x7 = laplacian_7x7 / 36.0

        # 初始化权重
        for i in range(self.c1):
            self.high_pass_3x3.weight.data[i, 0, :, :] = laplacian_3x3
            self.high_pass_5x5.weight.data[i, 0, :, :] = laplacian_5x5
            self.high_pass_7x7.weight.data[i, 0, :, :] = laplacian_7x7

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征 (B, C, H, W)

        Returns:
            out: 增强后的特征 (B, C2, H, W)
        """
        # ========== Step 1: 多尺度高频提取 ==========
        # 提取低频（平滑特征）
        low_freq_3x3 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        low_freq_5x5 = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)
        low_freq_7x7 = F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)

        # 计算高频（边缘/纹理）
        high_freq_3x3 = x - low_freq_3x3  # 细粒度边缘
        high_freq_5x5 = x - low_freq_5x5  # 中粒度纹理
        high_freq_7x7 = x - low_freq_7x7  # 粗粒度结构

        # 学习的高频增强
        high_freq_3x3 = self.high_pass_3x3(high_freq_3x3)
        high_freq_5x5 = self.high_pass_5x5(high_freq_5x5)
        high_freq_7x7 = self.high_pass_7x7(high_freq_7x7)

        # ========== Step 2: 多尺度自适应融合 ==========
        # 拼接三个尺度的高频特征
        multi_scale_high_freq = torch.cat([high_freq_3x3, high_freq_5x5, high_freq_7x7], dim=1)

        # 学习融合权重 (B, 3, 1, 1)
        fusion_weights = self.scale_fusion(multi_scale_high_freq)

        # 加权融合
        high_freq = (fusion_weights[:, 0:1, :, :] * high_freq_3x3 +
                     fusion_weights[:, 1:2, :, :] * high_freq_5x5 +
                     fusion_weights[:, 2:3, :, :] * high_freq_7x7)

        # ========== Step 3: 通道注意力 ==========
        # GAP + GMP
        gap = F.adaptive_avg_pool2d(high_freq, 1)  # (B, C, 1, 1)
        gmp = F.adaptive_max_pool2d(high_freq, 1)  # (B, C, 1, 1)
        channel_feat = torch.cat([gap, gmp], dim=1)  # (B, 2C, 1, 1)

        # 生成通道权重
        channel_weight = self.channel_attention(channel_feat)  # (B, C, 1, 1)

        # ========== Step 4: 空间注意力 ==========
        spatial_weight = self.spatial_attention(high_freq)  # (B, 1, H, W)

        # ========== Step 5: 双重注意力加权 + 残差连接 ==========
        out = x * channel_weight * spatial_weight + x

        # ========== Step 6: 输出投影 ==========
        out = self.proj(out)

        return out


class DSDP(nn.Module):
    """
    Dynamic Spatial Dependency-aware Module

    动态空间依赖感知模块，用于智能融合深浅层特征。

    核心思想：
    1. 轻量化Cross-Attention：Q来自浅层，K/V来自深层
    2. 高效计算：降低Attention复杂度
    3. 动态权重融合：学习最优融合比例
    4. 残差连接：保留原始特征

    Args:
        c1 (int): backbone特征通道数
        c2 (int): upsample特征通道数
        reduction (int): 通道压缩比，默认4
    """

    def __init__(self, c1, c2=None, reduction=4):
        super().__init__()
        c2 = c2 or c1
        self.c1 = c1
        self.c2 = c2

        # ========== 1. 通道对齐 ==========
        if c1 != c2:
            self.align = nn.Conv2d(c2, c1, 1)
        else:
            self.align = nn.Identity()

        # ========== 2. Q, K, V 投影 ==========
        mid_ch = max(c1 // reduction, 32)  # 压缩通道，降低计算量

        self.query = nn.Conv2d(c1, mid_ch, 1)  # Q: 来自backbone（浅层）
        self.key = nn.Conv2d(c1, mid_ch, 1)    # K: 来自upsample（深层）
        self.value = nn.Conv2d(c1, c1, 1)      # V: 来自upsample（深层）

        self.scale = mid_ch ** -0.5  # 缩放因子

        # ========== 3. 输出投影 ==========
        self.proj = nn.Sequential(
            nn.Conv2d(c1, c1, 1),
            nn.BatchNorm2d(c1)
        )

        # ========== 4. 动态融合权重 ==========
        self.fusion_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1 * 2, c1 // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // 4, 2, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入特征列表 [backbone_feat, upsample_feat]
               - backbone_feat: 来自backbone的浅层特征 (B, c1, H, W)
               - upsample_feat: 上采样后的深层特征 (B, c2, H, W)

        Returns:
            out: 融合后的特征，格式与Concat一致 (B, c1+c2, H, W)
        """
        backbone_feat, upsample_feat = x

        B, _, H, W = backbone_feat.shape

        # ========== Step 1: 通道对齐 ==========
        upsample_aligned = self.align(upsample_feat)  # (B, c1, H, W)

        # ========== Step 2: 生成 Q, K, V ==========
        Q = self.query(backbone_feat)         # (B, mid_ch, H, W)
        K = self.key(upsample_aligned)        # (B, mid_ch, H, W)
        V = self.value(upsample_aligned)      # (B, c1, H, W)

        # ========== Step 3: 高效 Attention 计算 ==========
        # Reshape: (B, C, H, W) → (B, C, N) where N = H*W
        Q = Q.view(B, -1, H * W)  # (B, mid_ch, N)
        K = K.view(B, -1, H * W)  # (B, mid_ch, N)
        V = V.view(B, -1, H * W)  # (B, c1, N)

        # 高效计算: Q @ (softmax(K) @ V^T)
        # 标准Attention: O(N^2 * C)，这里改为: O(N * C^2)
        K_softmax = F.softmax(K * self.scale, dim=-1)  # (B, mid_ch, N)
        context = torch.bmm(K_softmax, V.transpose(1, 2))  # (B, mid_ch, c1)
        out = torch.bmm(Q.transpose(1, 2), context)  # (B, N, c1)

        # Reshape back
        out = out.transpose(1, 2).view(B, self.c1, H, W)  # (B, c1, H, W)

        # ========== Step 4: 输出投影 + 残差 ==========
        out = self.proj(out) + backbone_feat

        # ========== Step 5: 动态权重融合 ==========
        # 学习融合权重
        fusion_input = torch.cat([out, upsample_aligned], dim=1)  # (B, 2*c1, H, W)
        weights = self.fusion_weight(fusion_input)  # (B, 2, 1, 1)

        w1 = weights[:, 0:1, :, :]  # backbone权重
        w2 = weights[:, 1:2, :, :]  # upsample权重

        # 动态加权融合
        fused = w1 * out + w2 * upsample_aligned  # (B, c1, H, W)

        # ========== Step 6: 返回 Concat 格式 ==========
        # 与原始Concat输出格式一致，可以无缝替换
        return torch.cat([fused, upsample_feat], dim=1)  # (B, c1+c2, H, W)


# 测试代码
if __name__ == "__main__":
    # 测试 MHFP
    print("=" * 50)
    print("Testing MHFP (Multi-scale High-Frequency Perception)")
    print("=" * 50)

    mhfp = MHFP(c1=256, c2=256, reduction=16)
    x = torch.randn(2, 256, 40, 40)
    out = mhfp(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in mhfp.parameters()):,}")

    # 测试 DSDP
    print("\n" + "=" * 50)
    print("Testing DSDP (Dynamic Spatial Dependency)")
    print("=" * 50)

    dsdp = DSDP(c1=256, c2=512, reduction=4)
    backbone_feat = torch.randn(2, 256, 40, 40)
    upsample_feat = torch.randn(2, 512, 40, 40)
    out = dsdp([backbone_feat, upsample_feat])
    print(f"Backbone feat shape: {backbone_feat.shape}")
    print(f"Upsample feat shape: {upsample_feat.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in dsdp.parameters()):,}")

    print("\n✅ All tests passed!")
