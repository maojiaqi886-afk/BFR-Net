"""
Paper-2 reproduction modules:
- Enhanced_SPPF
- C3K2 (YOLOv7-style transition-split-concat)
- A2C2F (attention -> split -> C2F aggregation)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Enhanced_SPPF(nn.Module):
    """Parallel multi-scale pooling SPPF."""

    def __init__(self, c1: int, c2: int):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = nn.Conv2d(c1, c_, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(c_)
        self.act1 = nn.SiLU()

        self.m1 = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.m2 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.m3 = nn.MaxPool2d(kernel_size=1, stride=1, padding=0)

        self.cv2 = nn.Conv2d(c_ * 4, c2, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.cv1(x)))
        y = torch.cat([x, self.m1(x), self.m2(x), self.m3(x)], dim=1)
        return self.act2(self.bn2(self.cv2(y)))


class C3K2(nn.Module):
    """YOLOv7-style C3K2 with transition-split-concat."""

    def __init__(self, c1: int, c2: int, n: int = 1, g: int = 1, e: float = 0.5, dropout: float = 0.0):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = nn.Conv2d(c1, self.c, 1, bias=False)
        self.cv2 = nn.Conv2d(c1, self.c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.c)
        self.bn2 = nn.BatchNorm2d(self.c)
        self.act = nn.SiLU()

        self.m = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(self.c, self.c, 3, padding=1, groups=g, bias=False),
                    nn.BatchNorm2d(self.c),
                    nn.SiLU(),
                )
                for _ in range(n)
            ]
        )

        self.cv3 = nn.Conv2d(2 * self.c, c2, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.m(self.act(self.bn1(self.cv1(x))))
        y2 = self.act(self.bn2(self.cv2(x)))
        return self.act(self.bn3(self.cv3(torch.cat((y1, y2), 1))))


class A2C2F(nn.Module):
    """Refined A2C2F: channel+spatial attention first, then C2F split/concat."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        self.c = c2 // 2

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.sa = nn.Sequential(
            nn.Conv2d(c1, 1, 7, padding=3, bias=False),
            nn.Sigmoid(),
        )

        self.cv1 = nn.Conv2d(c1, c2, 1, bias=False)
        self.m = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(self.c, self.c, 3, padding=1, bias=False),
                nn.BatchNorm2d(self.c),
                nn.SiLU(),
            )
            for _ in range(n)
        )
        self.cv2 = nn.Conv2d((2 + n) * self.c, c2, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.act2 = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x) * self.sa(x)
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.act2(self.bn2(self.cv2(torch.cat(y, 1))))
