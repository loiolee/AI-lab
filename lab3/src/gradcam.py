"""Grad-CAM：用梯度加权的方式定位模型决策关注的区域。

做法：对目标卷积层注册前向/反向钩子，取该层输出对某一类别分数的梯度，
在空间维求平均得到通道权重，加权求和后 ReLU，再上采样到输入尺寸。

ViT 没有卷积特征图，Grad-CAM 需要改写 token 的 reshape 规则，
本模块只覆盖 CNN 系列，调用时对 ViT 会显式报错。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_target_layer(model: nn.Module) -> nn.Module:
    """按模型结构返回最后一个卷积 stage，作为 Grad-CAM 的目标层。"""
    if hasattr(model, "layer4"):          # 自研 ResNet / torchvision & timm 的 ResNet
        return model.layer4[-1]
    if hasattr(model, "features"):        # SimpleCNN
        return model.features[-1]
    if hasattr(model, "blocks"):          # timm 的 MobileNetV3 系列
        return model.blocks[-1]
    raise ValueError(
        f"{type(model).__name__} 没有可用的卷积特征层，Grad-CAM 仅支持 CNN 系列")


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model
        self.target_layer = target_layer or get_target_layer(model)
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            self.target_layer.register_forward_hook(self._save_activation),
            self.target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module, _inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __call__(self, image: torch.Tensor, class_index: int | None = None) -> np.ndarray:
        """image: (1,3,H,W) 已归一化张量；返回 (H,W) 的 0~1 热力图。"""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if class_index is None:
            class_index = int(logits.argmax(dim=1))
        logits[0, class_index].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)      # 通道权重
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).cpu().numpy()


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.45,
                    colormap: str = "jet") -> np.ndarray:
    """把热力图叠加到 uint8 RGB 图像上，返回 uint8 结果。

    预训练模型把 32×32 上采样到 224 再推理，热图也是 224×224，而原图仍是 32×32。
    这里把原图放大到热图尺寸再融合，热图的细节才不会被缩没。
    """
    import matplotlib

    # matplotlib >= 3.9 移除了 cm.get_cmap，统一走 colormaps 注册表
    heat = matplotlib.colormaps[colormap](cam)[..., :3]
    base = image.astype(np.float32) / 255.0
    if base.shape[:2] != heat.shape[:2]:
        base = torch.from_numpy(base).permute(2, 0, 1)[None]
        base = F.interpolate(base, size=heat.shape[:2], mode="bilinear",
                             align_corners=False, antialias=True)
        base = base[0].permute(1, 2, 0).numpy()
    blended = (1 - alpha) * base + alpha * heat
    return np.clip(blended * 255, 0, 255).astype(np.uint8)
