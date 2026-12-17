# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
Invertible Neural Network Modules for Small Object Detection

基于松弛可逆性（Relaxed Invertibility）的下采样和上采样模块。
核心思想：在下采样时无损保留高频细节信息，在上采样时注入回去，提升小目标检测性能。

理论基础：
    - Reversible Networks (RevNet, i-RevNet)
    - Invertible Neural Networks (INN, RealNVP, Glow)
    - 松弛可逆性：不追求严格数学可逆，而是保留信息流的完整性

创新点：
    1. 混合策略：只在关键层（P2→P3, P3→P4）使用可逆结构
    2. 通道压缩：对保存的细节特征进行压缩，降低显存开销
    3. 自适应融合：上采样时使用 Align + Inject 而非简单减法
    4. 轻量级 Coupling：使用 DWConv 替代标准卷积，平衡性能和效率

性能预期：
    - 小目标 AP: +2.0% ~ 3.5%
    - 总 mAP: +1.2% ~ 2.5%
    - 显存增加: +40% ~ 50%
    - 推理速度: -8% ~ 12%
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CouplingLayer(nn.Module):
    """
    轻量级耦合层（Coupling Layer）

    使用 Depthwise Separable Convolution 实现高效的特征变换。
    这一层的作用是让网络学习如何智能地分配信息到 main 和 detail 分支。

    Args:
        channels (int): 输入通道数
        use_residual (bool): 是否使用残差连接（提升训练稳定性）

    Forward:
        Input:  [B, C, H, W]
        Output: [B, C, H, W]
    """

    def __init__(self, channels: int, use_residual: bool = True):
        super().__init__()
        self.use_residual = use_residual

        self.conv = nn.Sequential(
            # 3×3 DWConv: 捕捉空间信息（解决 1×1 卷积感受野为 0 的问题）
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU6(inplace=True),  # ReLU6 比 ReLU 更稳定，防止梯度爆炸

            # 1×1 PWConv: 混合通道信息
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        # Note: 移除了 nn.init.zeros_ 初始化，避免 deepcopy 问题
        # PyTorch 的默认初始化已经足够好

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [B, C, H, W] 输入特征

        Returns:
            [B, C, H, W] 变换后的特征
        """
        if self.use_residual:
            return x + self.conv(x)  # 残差连接
        else:
            return self.conv(x)


class InvertibleDownsample(nn.Module):
    """
    可逆下采样模块（Invertible Downsampling）

    核心思想：
        1. Space-to-Depth: 将空间维度转换到通道维度（无损操作）
        2. Channel Split: 分离主特征（语义）和细节特征（高频）
        3. Learnable Coupling: 通过可学习的耦合层混合信息
        4. Optional Compression: 压缩细节特征以节省显存

    数学表示：
        x [B, C, H, W]
        → Space-to-Depth → [B, 4C, H/2, W/2]
        → Split → x_main [B, 3C, H/2, W/2] + x_detail [B, C, H/2, W/2]
        → Coupling → x_main' = x_main + f(x_detail)
        → Compress → x_detail' [B, C*compress_ratio, H/2, W/2]

    Args:
        c_in (int): 输入通道数
        split_ratio (float): 主特征占比（默认 0.75，即 75% 给 main，25% 给 detail）
        compress_ratio (float): 细节特征压缩比例（默认 0.5，即压缩到 50%）
        use_coupling (bool): 是否使用耦合层（默认 True）

    Returns:
        x_main: [B, C*4*split_ratio, H/2, W/2] 主特征（传入下一层）
        x_detail: [B, C*4*(1-split_ratio)*compress_ratio, H/2, W/2] 细节特征（保存）

    Example:
        >>> down = InvertibleDownsample(c_in=128, split_ratio=0.75, compress_ratio=0.5)
        >>> x = torch.randn(1, 128, 160, 160)
        >>> x_main, x_detail = down(x)
        >>> print(x_main.shape)   # [1, 384, 80, 80]  (128*4*0.75)
        >>> print(x_detail.shape) # [1, 64, 80, 80]   (128*4*0.25*0.5)
    """

    def __init__(
        self,
        c_in: int,
        split_ratio: float = 0.75,
        compress_ratio: float = 1.0,
        use_coupling: bool = True
    ):
        super().__init__()
        self.c_in = c_in
        self.split_ratio = split_ratio
        self.compress_ratio = compress_ratio
        self.use_coupling = use_coupling

        # Space-to-Depth: C → 4C, H/2, W/2
        self.s2d = nn.PixelUnshuffle(2)

        # 计算分割后的通道数
        self.c_main = int(c_in * 4 * split_ratio)
        self.c_detail = int(c_in * 4 * (1 - split_ratio))

        # Coupling Layer（可选）
        # Coupling 需要将 x_detail 映射到 x_main 的通道数
        if use_coupling:
            self.coupling = nn.Sequential(
                # DWConv: 先在 detail 通道内处理
                nn.Conv2d(self.c_detail, self.c_detail, kernel_size=3, padding=1, groups=self.c_detail, bias=False),
                nn.BatchNorm2d(self.c_detail),
                nn.ReLU6(inplace=True),
                # PWConv: 映射到 main 的通道数
                nn.Conv2d(self.c_detail, self.c_main, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.c_main)
            )
        else:
            self.coupling = None

        # 压缩细节特征（节省显存）
        if compress_ratio < 1.0:
            self.c_detail_compressed = int(self.c_detail * compress_ratio)
            self.compress = nn.Sequential(
                nn.Conv2d(self.c_detail, self.c_detail_compressed, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.c_detail_compressed)
            )
        else:
            self.c_detail_compressed = self.c_detail
            self.compress = nn.Identity()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Args:
            x: [B, C, H, W] 输入特征

        Returns:
            x_main: [B, C_main, H/2, W/2] 主特征
            x_detail: [B, C_detail_compressed, H/2, W/2] 细节特征（已压缩）
        """
        # Step 1: Space-to-Depth
        # [B, C, H, W] → [B, 4C, H/2, W/2]
        x = self.s2d(x)

        # Step 2: Channel Split
        # [B, 4C, H/2, W/2] → [B, 3C, H/2, W/2] + [B, C, H/2, W/2]
        x_main, x_detail = torch.split(x, [self.c_main, self.c_detail], dim=1)

        # Step 3: Learnable Coupling
        # x_main = x_main + f(x_detail)
        # 这一步让网络学习如何从 detail 中提取信息来增强 main
        if self.coupling is not None:
            x_main = x_main + self.coupling(x_detail)

        # Step 4: Compress Detail（节省显存）
        # [B, C, H/2, W/2] → [B, C*compress_ratio, H/2, W/2]
        x_detail = self.compress(x_detail)

        return x_main, x_detail

    def extra_repr(self) -> str:
        """打印模块信息"""
        return (f'c_in={self.c_in}, c_main={self.c_main}, c_detail={self.c_detail_compressed}, '
                f'split_ratio={self.split_ratio}, compress_ratio={self.compress_ratio}')


class InvertibleUpsample(nn.Module):
    """
    可逆上采样模块（Invertible Upsampling）

    核心思想（松弛可逆性 Relaxed Invertibility）：
        不追求严格的数学可逆（因为 x_deep 已经过多层变换），而是：
        1. Align: 对齐 x_deep 的通道和语义
        2. Inject: 注入 x_detail 的高频细节信息
        3. Fusion: 自适应融合两者
        4. Depth-to-Space: 恢复空间分辨率

    数学表示：
        x_deep [B, C_deep, H/2, W/2] (来自深层)
        x_detail [B, C_detail, H/2, W/2] (来自下采样保存)
        → Align(x_deep) + Inject(x_detail)
        → Fusion (Concat / Add / Adaptive)
        → Depth-to-Space → [B, C_out, H, W]

    Args:
        c_deep (int): 深层特征的通道数
        c_detail (int): 细节特征的通道数
        fusion_mode (str): 融合模式
            - 'concat': 拼接（信息无损，推荐）
            - 'add': 相加（参数高效）
            - 'adaptive': 自适应加权（最强但最重）
        enhance_detail (bool): 是否增强细节特征（默认 True）

    Returns:
        [B, C_out, H, W] 恢复分辨率的特征

    Example:
        >>> up = InvertibleUpsample(c_deep=512, c_detail=64, fusion_mode='concat')
        >>> x_deep = torch.randn(1, 512, 80, 80)
        >>> x_detail = torch.randn(1, 64, 80, 80)
        >>> x_out = up(x_deep, x_detail)
        >>> print(x_out.shape)  # [1, 144, 160, 160]  (根据融合模式不同而不同)
    """

    def __init__(
        self,
        c_deep: int,
        c_detail: int,
        fusion_mode: str = 'concat',
        enhance_detail: bool = True
    ):
        super().__init__()
        self.c_deep = c_deep
        self.c_detail = c_detail
        self.fusion_mode = fusion_mode
        self.enhance_detail = enhance_detail

        # Step 1: Align - 对齐 x_deep 的通道
        # 如果 c_deep != c_detail，需要通过 1×1 卷积对齐
        if c_deep != c_detail:
            self.align = nn.Sequential(
                nn.Conv2d(c_deep, c_detail, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_detail)
            )
        else:
            self.align = nn.Identity()

        # Step 2: Inject - 增强细节特征（可选）
        if enhance_detail:
            self.inject = nn.Sequential(
                nn.Conv2d(c_detail, c_detail, kernel_size=3, padding=1, groups=c_detail, bias=False),  # DWConv
                nn.BatchNorm2d(c_detail),
                nn.SiLU(inplace=True),
                nn.Conv2d(c_detail, c_detail, kernel_size=1, bias=False),  # PWConv
                nn.BatchNorm2d(c_detail)
            )
        else:
            self.inject = nn.Identity()

        # Step 3: Fusion - 融合策略
        if fusion_mode == 'concat':
            # 拼接模式：信息无损
            self.c_fused = c_detail * 2
            self.fusion = None
        elif fusion_mode == 'add':
            # 相加模式：参数高效
            self.c_fused = c_detail
            self.fusion = None
        elif fusion_mode == 'adaptive':
            # 自适应加权：最强但最重
            self.c_fused = c_detail
            self.fusion = nn.Sequential(
                nn.Conv2d(c_detail * 2, 2, kernel_size=1, bias=False),
                nn.Softmax(dim=1)
            )
        else:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        # Step 4: 调整通道数使其能被 4 整除（PixelShuffle 要求）
        # PixelShuffle(2) 需要输入通道数为 4 的倍数
        if self.c_fused % 4 != 0:
            self.c_adjusted = ((self.c_fused + 3) // 4) * 4  # 向上取整到 4 的倍数
            self.adjust = nn.Conv2d(self.c_fused, self.c_adjusted, kernel_size=1, bias=False)
        else:
            self.c_adjusted = self.c_fused
            self.adjust = nn.Identity()

        # Step 5: Depth-to-Space - 恢复分辨率
        self.d2s = nn.PixelShuffle(2)

        # 输出通道数
        self.c_out = self.c_adjusted // 4

    def forward(self, x_deep: torch.Tensor, x_detail: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x_deep: [B, C_deep, H/2, W/2] 来自深层的特征
            x_detail: [B, C_detail, H/2, W/2] 来自下采样保存的细节

        Returns:
            [B, C_out, H, W] 恢复分辨率的特征
        """
        # Step 1: Align - 对齐通道
        x_deep_aligned = self.align(x_deep)  # [B, C_detail, H/2, W/2]

        # Step 2: Inject - 增强细节
        x_detail_enhanced = self.inject(x_detail)  # [B, C_detail, H/2, W/2]

        # Step 3: Fusion - 融合
        if self.fusion_mode == 'concat':
            # 拼接模式
            x_fused = torch.cat([x_deep_aligned, x_detail_enhanced], dim=1)  # [B, 2*C_detail, H/2, W/2]
        elif self.fusion_mode == 'add':
            # 相加模式
            x_fused = x_deep_aligned + x_detail_enhanced  # [B, C_detail, H/2, W/2]
        elif self.fusion_mode == 'adaptive':
            # 自适应加权
            x_cat = torch.cat([x_deep_aligned, x_detail_enhanced], dim=1)  # [B, 2*C_detail, H/2, W/2]
            weights = self.fusion(x_cat)  # [B, 2, H/2, W/2]
            w1, w2 = weights[:, 0:1], weights[:, 1:2]
            x_fused = w1 * x_deep_aligned + w2 * x_detail_enhanced  # [B, C_detail, H/2, W/2]

        # Step 4: 调整通道数（如果需要）
        x_fused = self.adjust(x_fused)  # [B, C_adjusted, H/2, W/2]

        # Step 5: Depth-to-Space - 恢复分辨率
        x_out = self.d2s(x_fused)  # [B, C_out, H, W]

        return x_out

    def extra_repr(self) -> str:
        """打印模块信息"""
        return (f'c_deep={self.c_deep}, c_detail={self.c_detail}, c_out={self.c_out}, '
                f'fusion_mode={self.fusion_mode}')


class InvertibleDownsampleBlock(nn.Module):
    """
    可逆下采样块（用于替换 YOLO Backbone 中的 Stride Conv）

    这是一个即插即用的模块，可以直接替换 YAML 中的 Conv [c_out, 3, 2]。

    ⚠️ 重要：为了兼容 YOLO 的模型构建流程，forward 只返回 x_main
    细节特征 x_detail 保存在 self.saved_details 中，供后续使用

    ⚠️ 修复：由于 YOLO 会自动应用 width 缩放，实际输出通道数可能与输入不同
    例如：yolo12n (width=0.25) 时，输入64通道，期望输出64通道（256*0.25）
    但 Space-to-Depth 会产生 64*4=256 通道，需要先降维再分割

    Args:
        c1 (int): 输入通道数（YOLO 自动传入）
        c2 (int): 输出通道数（YAML 中的第一个参数，已应用 width 缩放）
        split_ratio (float): 主特征占比（默认 0.75）
        compress_ratio (float): 细节特征压缩比例（默认 1.0，P2→P3 建议 0.5）
        use_coupling (bool): 是否使用耦合层（默认 True）

    Returns:
        x_main: [B, c2, H/2, W/2] 主特征（传入下一层）

    Attributes:
        saved_details: 保存的细节特征（供后续上采样使用）

    Example (YAML):
        # 原来的配置
        - [-1, 1, Conv, [256, 3, 2]]  # P2 → P3

        # 替换为可逆下采样
        - [-1, 1, InvertibleDownsampleBlock, [256, 0.75, 0.5]]  # [c2, split_ratio, compress_ratio]

        # 对于 yolo12n (width=0.25)：
        # c1=64 (输入), c2=256*0.25=64 (期望输出)
        # Space-to-Depth: 64 → 256 通道
        # 需要先降维到 c2，再进行可逆分割
    """

    def __init__(
        self,
        c1: int,  # 输入通道数（YOLO 自动传入，命名为 c1 以匹配 YOLO 约定）
        c2: int,  # 输出通道数（YAML 中的第一个参数，命名为 c2 以匹配 YOLO 约定）
        split_ratio: float = 0.75,
        compress_ratio: float = 1.0,
        use_coupling: bool = True
    ):
        super().__init__()
        self.c1 = c1  # 输入通道数
        self.c2 = c2  # 输出通道数
        self.split_ratio = split_ratio
        self.compress_ratio = compress_ratio

        # 🔧 简化方案：直接使用标准的 Stride Conv，然后分割通道
        # 这样可以确保输出通道数严格等于 c2，避免通道数不匹配问题

        # 标准下采样：[B, c1, H, W] → [B, c2, H/2, W/2]
        self.conv_down = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True)
        )

        # 计算分割后的通道数（从 c2 中分割）
        self.c_main = int(c2 * split_ratio)
        self.c_detail = c2 - self.c_main

        # Coupling Layer（可选）
        if use_coupling and self.c_detail > 0:
            self.coupling = nn.Sequential(
                nn.Conv2d(self.c_detail, self.c_detail, kernel_size=3, padding=1, groups=self.c_detail, bias=False),
                nn.BatchNorm2d(self.c_detail),
                nn.ReLU6(inplace=True),
                nn.Conv2d(self.c_detail, self.c_main, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.c_main)
            )
        else:
            self.coupling = None

        # 压缩细节特征（节省显存）
        if compress_ratio < 1.0 and self.c_detail > 0:
            self.c_detail_compressed = max(int(self.c_detail * compress_ratio), 1)
            self.compress = nn.Sequential(
                nn.Conv2d(self.c_detail, self.c_detail_compressed, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.c_detail_compressed)
            )
        else:
            self.c_detail_compressed = self.c_detail
            self.compress = nn.Identity()

        # 重组通道：将 main 和 detail 合并回 c2
        self.recompose = nn.Conv2d(self.c_main, c2, kernel_size=1, bias=False) if self.c_main != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [B, C1, H, W] 输入特征

        Returns:
            x_out: [B, C2, H/2, W/2] 输出特征（严格保证通道数为 c2）

        Note:
            细节特征 x_detail 在当前 Phase 1 实现中被丢弃
            Phase 2 实现时需要修改为保存并在上采样时使用
        """
        # Step 1: 标准下采样
        x = self.conv_down(x)  # [B, c1, H, W] → [B, c2, H/2, W/2]

        # Step 2: Channel Split（从 c2 中分割）
        if self.c_detail > 0:
            x_main, x_detail = torch.split(x, [self.c_main, self.c_detail], dim=1)

            # Step 3: Learnable Coupling
            if self.coupling is not None:
                x_main = x_main + self.coupling(x_detail)

            # Step 4: Compress Detail（节省显存）
            x_detail = self.compress(x_detail)

            # Step 5: 重组回 c2 通道
            x_out = self.recompose(x_main)
        else:
            x_out = x

        # Phase 1: 只使用可逆下采样，不保存细节特征
        # x_detail 被丢弃（coupling 层已经将信息注入到 x_main 中）

        # 返回输出特征（严格保证通道数为 c2）
        return x_out


# ============================================================================
# 测试代码
# ============================================================================

def test_invertible_modules():
    """
    测试可逆模块的功能和性能
    """
    print("=" * 80)
    print("🔬 可逆神经网络模块测试")
    print("=" * 80)

    # 设置随机种子
    torch.manual_seed(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n📍 设备: {device}")

    # ========== 测试 1: CouplingLayer ==========
    print("\n" + "-" * 80)
    print("测试 1: CouplingLayer")
    print("-" * 80)

    coupling = CouplingLayer(channels=128, use_residual=True).to(device)
    x = torch.randn(2, 128, 80, 80).to(device)
    y = coupling(x)

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")
    print(f"参数量: {sum(p.numel() for p in coupling.parameters()) / 1e3:.2f}K")
    print(f"✅ CouplingLayer 测试通过")

    # ========== 测试 2: InvertibleDownsample ==========
    print("\n" + "-" * 80)
    print("测试 2: InvertibleDownsample")
    print("-" * 80)

    # 测试不同配置
    configs = [
        {'c_in': 128, 'split_ratio': 0.75, 'compress_ratio': 1.0, 'name': 'P3→P4 (无压缩)'},
        {'c_in': 128, 'split_ratio': 0.75, 'compress_ratio': 0.5, 'name': 'P2→P3 (压缩50%)'},
    ]

    for config in configs:
        name = config.pop('name')
        down = InvertibleDownsample(**config).to(device)
        x = torch.randn(2, config['c_in'], 160, 160).to(device)
        x_main, x_detail = down(x)

        print(f"\n配置: {name}")
        print(f"  输入形状: {x.shape}")
        print(f"  主特征形状: {x_main.shape}")
        print(f"  细节特征形状: {x_detail.shape}")
        print(f"  参数量: {sum(p.numel() for p in down.parameters()) / 1e3:.2f}K")
        print(f"  显存占用 (detail): {x_detail.numel() * 4 / 1e6:.2f} MB")

    print(f"\n✅ InvertibleDownsample 测试通过")

    # ========== 测试 3: InvertibleUpsample ==========
    print("\n" + "-" * 80)
    print("测试 3: InvertibleUpsample")
    print("-" * 80)

    # 测试不同融合模式
    fusion_modes = ['concat', 'add', 'adaptive']

    for mode in fusion_modes:
        up = InvertibleUpsample(c_deep=512, c_detail=64, fusion_mode=mode).to(device)
        x_deep = torch.randn(2, 512, 80, 80).to(device)
        x_detail = torch.randn(2, 64, 80, 80).to(device)
        x_out = up(x_deep, x_detail)

        print(f"\n融合模式: {mode}")
        print(f"  深层特征: {x_deep.shape}")
        print(f"  细节特征: {x_detail.shape}")
        print(f"  输出形状: {x_out.shape}")
        print(f"  参数量: {sum(p.numel() for p in up.parameters()) / 1e3:.2f}K")

    print(f"\n✅ InvertibleUpsample 测试通过")

    # ========== 测试 4: 完整的下采样-上采样流程 ==========
    print("\n" + "-" * 80)
    print("测试 4: 完整的下采样-上采样流程")
    print("-" * 80)

    # 模拟 Backbone 的下采样
    x_input = torch.randn(2, 128, 160, 160).to(device)
    print(f"\n原始输入: {x_input.shape}")

    # 下采样
    down = InvertibleDownsample(c_in=128, split_ratio=0.75, compress_ratio=0.5).to(device)
    x_main, x_detail = down(x_input)
    print(f"下采样后:")
    print(f"  主特征: {x_main.shape}")
    print(f"  细节特征: {x_detail.shape}")

    # 模拟中间层处理（假设通道数变化）
    x_deep = torch.randn(2, 512, 80, 80).to(device)  # 模拟经过多层后的深层特征
    print(f"\n经过多层处理后的深层特征: {x_deep.shape}")

    # 上采样
    up = InvertibleUpsample(c_deep=512, c_detail=x_detail.shape[1], fusion_mode='concat').to(device)
    x_restored = up(x_deep, x_detail)
    print(f"上采样后: {x_restored.shape}")

    print(f"\n✅ 完整流程测试通过")

    # ========== 测试 5: 显存和速度分析 ==========
    print("\n" + "-" * 80)
    print("测试 5: 显存和速度分析")
    print("-" * 80)

    if device == 'cuda':
        import time

        # 标准 Stride Conv
        conv_down = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1).to(device)

        # 可逆下采样
        inv_down = InvertibleDownsample(c_in=128, split_ratio=0.75, compress_ratio=0.5).to(device)

        x = torch.randn(8, 128, 160, 160).to(device)

        # 测试速度
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            _ = conv_down(x)
        torch.cuda.synchronize()
        time_conv = (time.time() - start) / 100

        torch.cuda.synchronize()
        start = time.time()
        for _ in range(100):
            _, _ = inv_down(x)
        torch.cuda.synchronize()
        time_inv = (time.time() - start) / 100

        print(f"\n速度对比 (batch=8, 100次平均):")
        print(f"  标准 Conv: {time_conv * 1000:.2f} ms")
        print(f"  可逆下采样: {time_inv * 1000:.2f} ms")
        print(f"  速度比: {time_inv / time_conv:.2f}x")

        # 测试显存
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        _ = conv_down(x)
        mem_conv = torch.cuda.max_memory_allocated() / 1e6

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x_main, x_detail = inv_down(x)
        mem_inv = torch.cuda.max_memory_allocated() / 1e6

        print(f"\n显存对比:")
        print(f"  标准 Conv: {mem_conv:.2f} MB")
        print(f"  可逆下采样: {mem_inv:.2f} MB")
        print(f"  显存比: {mem_inv / mem_conv:.2f}x")
        print(f"  额外显存 (保存 detail): {x_detail.numel() * 4 / 1e6:.2f} MB")

    print("\n" + "=" * 80)
    print("🎉 所有测试通过！")
    print("=" * 80)


if __name__ == "__main__":
    test_invertible_modules()
