# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

"""
WaveletADown_Fixed 超参数配置文件

基于训练结果分析 (mAP50=0.749, 与基线持平):
- 问题1: Beta=0.8 过高，引入过多高频噪声
- 问题2: Dropout=0.1 不足，模块内部过拟合
- 问题3: 训练不稳定，需要更保守的初始化

改进策略:
1. 降低Beta (0.8 → 0.3-0.5)
2. 增加Dropout (0.1 → 0.15-0.2)
3. 可选：禁用Channel Attention (减少复杂度)
"""

# ============================================================================
# 配置方案 (从保守到激进)
# ============================================================================

# 方案1: 保守配置 (推荐首选)
# 适用场景: 基线已经很强，需要稳定提升
CONFIG_CONSERVATIVE = {
    'beta': 0.3,           # 低频为主，高频为辅
    'dropout': 0.15,       # 中等正则化
    'use_channel_attn': True,  # 保留通道注意力
    'description': '保守配置 - 稳定性优先，预期+0.5-1.0% mAP'
}

# 方案2: 平衡配置 (推荐)
# 适用场景: 追求性能与稳定性平衡
CONFIG_BALANCED = {
    'beta': 0.5,           # 平衡低频和高频
    'dropout': 0.15,       # 中等正则化
    'use_channel_attn': True,  # 保留通道注意力
    'description': '平衡配置 - 性能与稳定性兼顾，预期+1.0-1.5% mAP'
}

# 方案3: 激进配置 (高风险高回报)
# 适用场景: 基线较弱，愿意冒险追求大幅提升
CONFIG_AGGRESSIVE = {
    'beta': 0.7,           # 高频权重较高
    'dropout': 0.2,        # 强正则化
    'use_channel_attn': True,  # 保留通道注意力
    'description': '激进配置 - 追求最大性能，预期+1.5-2.5% mAP (风险较高)'
}

# 方案4: 简化配置 (最稳定) - 🔥 V4 Lite 使用此配置
# 适用场景: 轻量化优化，减少参数和计算量，同时保持或提升性能
CONFIG_SIMPLIFIED = {
    'beta': 0.3,           # 🔥 V4 Lite: 0.4 -> 0.3 (更保守的高频权重)
    'dropout': 0.15,       # 中等正则化
    'use_channel_attn': False,  # 禁用通道注意力 (减少11%参数)
    'description': '简化配置 - V4 Lite轻量化，参数-11%，预期mAP +0.2~0.6%'
}

# ============================================================================
# 默认配置 (V4 Lite: 使用简化配置 - 轻量化优化)
# ============================================================================
# V3 使用: CONFIG_BALANCED (beta=0.5, use_channel_attn=True)
# V4 Lite 使用: CONFIG_SIMPLIFIED (beta=0.3, use_channel_attn=False)
DEFAULT_CONFIG = CONFIG_SIMPLIFIED  # 🔥 V4 Lite: 轻量化优化

# ============================================================================
# 使用说明
# ============================================================================
"""
在 block.py 中修改 WaveletADown_Fixed 类:

from ultralytics.nn.modules.wavelet_configs import DEFAULT_CONFIG

class WaveletADown_Fixed(nn.Module):
    def __init__(self, c1: int, c2: int, config: dict = None):
        super().__init__()

        # 加载配置
        cfg = config if config is not None else DEFAULT_CONFIG
        beta_init = cfg['beta']
        dropout = cfg['dropout']
        use_channel_attn = cfg['use_channel_attn']

        # ... 使用配置初始化模块 ...
        self.beta = nn.Parameter(torch.ones(1) * beta_init)

        # Dropout
        self.hf_project = nn.Sequential(
            ...,
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )

        # Channel Attention (可选)
        if use_channel_attn:
            self.channel_attention = nn.Sequential(...)
        else:
            self.channel_attention = None

或者在 YAML 中指定:
  - [-1, 1, WaveletADown_Fixed, [256, 0.3, 0.15, True]]  # [c2, beta, dropout, use_ca]
"""
