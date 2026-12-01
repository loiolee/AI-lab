"""面向 CIFAR-10 的 ResNet-18 及其注意力变体。

与 ImageNet 版 ResNet 的差别：首层用 3×3 步长 1 卷积替代 7×7 + MaxPool，
不做 4 倍下采样，因此在 32×32 输入上仍有 32→32→16→8→4 的特征图，
最后一个 stage 输出 4×4，既能保留空间细节又不至于让计算量爆炸。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import CBAM, SEBlock


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    """ResNet 基础残差块，可选在残差相加前插入 SE 或 CBAM。"""

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        attention: str | None = None,
    ):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes * self.expansion, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * self.expansion),
            )

        if attention == "se":
            self.attn = SEBlock(planes)
        elif attention == "cbam":
            self.attn = CBAM(planes)
        elif attention in (None, "none"):
            self.attn = nn.Identity()
        else:
            raise ValueError(f"未知注意力类型 {attention!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.attn(out)
        out += self.shortcut(x)
        return self.relu(out)


class ResNetCIFAR(nn.Module):
    """可配置 stage 数与注意力类型的 CIFAR 版 ResNet。"""

    def __init__(
        self,
        num_classes: int = 10,
        layers: tuple[int, ...] = (2, 2, 2, 2),
        attention: str | None = None,
        width: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_planes = width
        self.stem = nn.Sequential(
            conv3x3(3, width, stride=1),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(width, layers[0], stride=1, attention=attention)
        self.layer2 = self._make_layer(width * 2, layers[1], stride=2, attention=attention)
        self.layer3 = self._make_layer(width * 4, layers[2], stride=2, attention=attention)
        self.layer4 = self._make_layer(width * 8, layers[3], stride=2, attention=attention)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(width * 8, num_classes)
        self._init_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int, attention: str | None) -> nn.Sequential:
        layers = [BasicBlock(self.in_planes, planes, stride, attention)]
        self.in_planes = planes
        layers += [BasicBlock(self.in_planes, planes, 1, attention) for _ in range(blocks - 1)]
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def resnet18_cifar(num_classes: int = 10, attention: str | None = None, dropout: float = 0.0) -> ResNetCIFAR:
    """ResNet-18（CIFAR 版），attention 可选 ``se`` / ``cbam``。"""
    return ResNetCIFAR(num_classes=num_classes, layers=(2, 2, 2, 2), attention=attention, dropout=dropout)


def resnet34_cifar(num_classes: int = 10, attention: str | None = None, dropout: float = 0.0) -> ResNetCIFAR:
    """ResNet-34（CIFAR 版），用于验证「加深网络」是否还有收益。"""
    return ResNetCIFAR(num_classes=num_classes, layers=(3, 4, 6, 3), attention=attention, dropout=dropout)
