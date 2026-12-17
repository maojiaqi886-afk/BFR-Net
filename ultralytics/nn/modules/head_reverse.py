#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DetectFR_Reverse: P3→P5 反向特征重建

🔥 核心创新：反转重建方向，从 P3 重建 P5
============================================

**为什么需要反向重建？**
1. 原始 FR (P5→P3)：
   - P5 信息不足，难以重建细粒度的 P3
   - 与 BFSA 增强的 P3 产生优化冲突
   - 组合效果：0.932 < 单个 FR (0.941)

2. 反向 FR (P3→P5)：
   - P3 信息丰富，可以有效重建 P5
   - 与 BFSA 协同：BFSA 增强 P3 → FR 利用增强后的 P3 重建 P5
   - 预期效果：组合 > 单个 FR (0.941)

**架构设计（极简版）**
============================================
1. 特征提取器：1×1 Conv (256→1024)
2. 特征下采样器：MaxPool 4× (80×80 → 20×20)
3. 特征重建 Loss：L1 Loss + Cosine Similarity

**优势**
============================================
✅ 顺向传播：P3 (BFSA增强) → P5 (重建目标)
✅ 信息充足：增强后的 P3 有更丰富的特征
✅ 无冲突：不再要求 P5 重建被增强的 P3
✅ 协同增强：BFSA 提供更好的 P3 → FR 利用它重建 P5
"""

import torch
import torch.nn as nn
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.modules.conv import Conv


class DetectFR_Reverse(Detect):
    """
    YOLO Detection head with Reverse Feature Reconstruction (P3→P5).

    核心创新：反转重建方向，从 P3 重建 P5

    Attributes:
        fr_extractor (Conv): P3 特征提取器 (256→1024)
        fr_downsampler (nn.MaxPool2d): 特征下采样器 (80×80 → 20×20)

    Examples:
        >>> detect_fr_reverse = DetectFR_Reverse(nc=80, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = detect_fr_reverse(x)
    """

    def __init__(self, nc: int = 80, ch: tuple = ()):
        """
        Initialize DetectFR_Reverse with P3→P5 feature reconstruction.

        Args:
            nc (int): Number of classes.
            ch (tuple): Tuple of channel sizes from backbone feature maps (P3, P4, P5).
        """
        super().__init__(nc, ch)

        # 假设 ch = (256, 512, 1024) 对应 P3, P4, P5
        assert len(ch) == 3, "DetectFR_Reverse requires 3 feature levels (P3, P4, P5)"

        # === 反向特征重建分支（极简版）===
        # 目标：从 P3 (256, 80, 80) 重建 P5 (1024, 20, 20) 的特征

        # 🔥 极简设计: 1层 1×1 Conv + MaxPool
        # 256 → 1024（直接升维）
        self.fr_extractor = Conv(ch[0], ch[2], 1)  # 使用 1×1 卷积

        # 🔥 MaxPool 下采样（计算量小）
        # 80×80 → 20×20（4倍下采样）
        self.fr_downsampler = nn.MaxPool2d(kernel_size=4, stride=4)

        # Fix deepcopy issue
        self._fix_deepcopy_issue()

    def bias_init(self):
        """Initialize Detect() biases and fix deepcopy issue."""
        super().bias_init()
        self._fix_deepcopy_issue()

    def _fix_deepcopy_issue(self):
        """Fix deepcopy protocol issue by ensuring all parameters are leaf tensors."""
        for name, module in self.named_modules():
            if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                if hasattr(module, 'weight') and module.weight is not None:
                    module.weight = nn.Parameter(module.weight.detach().clone().requires_grad_(True))
                if hasattr(module, 'bias') and module.bias is not None:
                    module.bias = nn.Parameter(module.bias.detach().clone().requires_grad_(True))
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(module, 'weight') and module.weight is not None:
                    module.weight = nn.Parameter(module.weight.detach().clone().requires_grad_(True))
                if hasattr(module, 'bias') and module.bias is not None:
                    module.bias = nn.Parameter(module.bias.detach().clone().requires_grad_(True))

    def forward(self, x: list[torch.Tensor]) -> tuple[list[torch.Tensor], dict] | tuple:
        """
        Perform forward pass with detection and reverse feature reconstruction.

        Args:
            x (list[torch.Tensor]): Input feature maps [P3, P4, P5].
                P3: (B, 256, 80, 80) - 源特征（用于重建）
                P4: (B, 512, 40, 40)
                P5: (B, 1024, 20, 20) - 目标特征（Ground Truth）

        Returns:
            During training: (detection_outputs, fr_dict)
            During validation: ((inference_output, detection_outputs), fr_dict)
                fr_dict = {
                    'reconstructed': (B, 1024, 20, 20) 重建的 P5 特征,
                    'target': (B, 1024, 20, 20) 真实的 P5 特征
                }
        """
        # === 反向特征重建分支：训练和验证时都计算 ===
        # 保存原始特征用于检测
        x_det = [xi.clone() for xi in x]

        # 1. 从 P3 提取特征
        p3_feat = x[0]  # (B, 256, 80, 80)
        fr_feat = self.fr_extractor(p3_feat)  # (B, 1024, 80, 80)

        # 2. 下采样到 P5 分辨率（直接作为重建结果）
        fr_reconstructed = self.fr_downsampler(fr_feat)  # (B, 1024, 20, 20)

        # 3. 目标特征（P5）
        # ✅ 关键：detach P5 target，避免梯度冲突
        # FR Loss 只通过 fr_reconstructed 回传梯度到 P3 和 FR 分支
        p5_target = x[2].detach()  # (B, 1024, 20, 20) - detach 阻止梯度回传

        # 4. 构建返回字典
        fr_dict = {
            'reconstructed': fr_reconstructed,
            'target': p5_target
        }

        # === 检测分支：标准 YOLO 检测 ===
        if self.end2end:
            det_out = self.forward_end2end(x_det)
            if self.training:
                return det_out, fr_dict
            return det_out, fr_dict
        else:
            for i in range(self.nl):
                x_det[i] = torch.cat((self.cv2[i](x_det[i]), self.cv3[i](x_det[i])), 1)

            if self.training:
                # 训练模式：返回检测输出 + FR 字典
                return x_det, fr_dict

            # 验证/推理模式：返回标准格式
            y = self._inference(x_det)
            if self.export:
                return y
            else:
                return y, (x_det, fr_dict)
