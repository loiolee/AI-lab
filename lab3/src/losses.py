"""损失函数：标签平滑、Mixup / CutMix 及其软标签交叉熵。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftTargetCrossEntropy(nn.Module):
    """配合 Mixup/CutMix 的软标签交叉熵，标签为 one-hot 混合后的概率分布。"""

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sum(-target * F.log_softmax(logits, dim=-1), dim=-1))


class MixupCutmix:
    """以概率 ``prob`` 对 batch 做 Mixup 或 CutMix，返回 (混合输入, 软标签)。

    Mixup 在像素层面做线性插值；CutMix 把一个矩形区域替换为另一张图，
    并按面积比例混合标签。两者都只在训练时启用。
    """

    def __init__(
        self,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        prob: float = 0.5,
        num_classes: int = 10,
        seed: int | None = None,
    ):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.prob = prob
        self.num_classes = num_classes
        self.rng = np.random.default_rng(seed)
        self.enabled = mixup_alpha > 0 or cutmix_alpha > 0

    def _rand_bbox(self, height: int, width: int, lam: float) -> tuple[int, int, int, int]:
        cut_ratio = np.sqrt(1.0 - lam)
        cut_h, cut_w = int(height * cut_ratio), int(width * cut_ratio)
        cy, cx = self.rng.integers(height), self.rng.integers(width)
        y1, y2 = np.clip([cy - cut_h // 2, cy + cut_h // 2], 0, height)
        x1, x2 = np.clip([cx - cut_w // 2, cx + cut_w // 2], 0, width)
        return int(y1), int(y2), int(x1), int(x2)

    def __call__(self, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        onehot = F.one_hot(targets, self.num_classes).float()
        if not self.enabled or self.rng.random() > self.prob:
            return inputs, onehot

        index = torch.randperm(inputs.size(0), device=inputs.device)
        use_cutmix = self.cutmix_alpha > 0 and (self.mixup_alpha <= 0 or self.rng.random() < 0.5)

        if use_cutmix:
            lam = float(self.rng.beta(self.cutmix_alpha, self.cutmix_alpha))
            y1, y2, x1, x2 = self._rand_bbox(inputs.size(2), inputs.size(3), lam)
            inputs[:, :, y1:y2, x1:x2] = inputs[index, :, y1:y2, x1:x2]
            lam = 1.0 - ((y2 - y1) * (x2 - x1) / (inputs.size(2) * inputs.size(3)))
        else:
            lam = float(self.rng.beta(self.mixup_alpha, self.mixup_alpha))
            inputs = lam * inputs + (1.0 - lam) * inputs[index]

        return inputs, lam * onehot + (1.0 - lam) * onehot[index]


def build_criterion(label_smoothing: float = 0.0, use_soft: bool = False) -> nn.Module:
    """训练/评估统一入口：软标签时用 SoftTargetCrossEntropy，否则用带平滑的 CE。"""
    if use_soft:
        return SoftTargetCrossEntropy()
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
