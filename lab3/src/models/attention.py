"""注意力模块：SE（Squeeze-Excitation）与 CBAM（通道 + 空间）。

两者都作为即插即用模块插入卷积块之后，不改变特征图尺寸，
便于与不加注意力的同构网络做严格对照（参数量差异很小）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """SE：全局平均池化得到通道描述子，经瓶颈 MLP 生成通道权重后重标定。

    参数量 = 2 * C^2 / r，对 ResNet-18 约 0.1M，几乎不增加计算量。
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        weight = self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)
        return x * weight


class ChannelAttention(nn.Module):
    """CBAM 的通道分支：同时用平均池化与最大池化，共享 MLP 后相加。"""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))
        return x * weight


class SpatialAttention(nn.Module):
    """CBAM 的空间分支：沿通道维做平均/最大池化，7×7 卷积生成空间权重。"""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.amax(x, dim=1, keepdim=True)
        weight = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * weight


class CBAM(nn.Module):
    """通道注意力 + 空间注意力串联。"""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))
