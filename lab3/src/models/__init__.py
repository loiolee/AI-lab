"""模型注册表：按名字构建模型，并声明各自需要的输入尺寸。

七个模型分三类：
    轻量基线   simple_cnn              32×32，从零训练
    自研骨干   resnet18 / se_resnet18 / resnet34   32×32，从零训练（SE 版为注意力对照）
    预训练微调 resnet18_pt / mobilenetv3_pt / vit_b16_pt   224×224，ImageNet 权重

预训练权重通过 timm 从 HuggingFace 获取；国内直连 huggingface.co 往往不可用，
因此默认把 HF_ENDPOINT 指向 hf-mirror.com（可用环境变量覆盖）。
"""

from __future__ import annotations

import os

# 必须在 import timm 之前设置，huggingface_hub 在导入时读取该变量
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from dataclasses import dataclass  # noqa: E402

import timm  # noqa: E402
import torch.nn as nn  # noqa: E402

from .resnet import resnet18_cifar, resnet34_cifar  # noqa: E402
from .simple_cnn import SimpleCNN  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    name: str
    input_size: int
    pretrained: bool
    family: str
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "simple_cnn": ModelSpec(
        "simple_cnn", 32, False, "CNN", "3 stage 轻量 CNN（无残差），性能下限基线"),
    "resnet18": ModelSpec(
        "resnet18", 32, False, "ResNet", "ResNet-18（CIFAR 版），从零训练"),
    "se_resnet18": ModelSpec(
        "se_resnet18", 32, False, "ResNet+SE", "ResNet-18 + SE 通道注意力"),
    "cbam_resnet18": ModelSpec(
        "cbam_resnet18", 32, False, "ResNet+CBAM", "ResNet-18 + CBAM（通道 + 空间注意力）"),
    "resnet34": ModelSpec(
        "resnet34", 32, False, "ResNet", "ResNet-34（CIFAR 版），验证加深收益"),
    "resnet18_pt": ModelSpec(
        "resnet18_pt", 224, True, "ResNet", "ImageNet 预训练 ResNet-18 微调"),
    "mobilenetv3_pt": ModelSpec(
        "mobilenetv3_pt", 224, True, "MobileNet", "ImageNet 预训练 MobileNetV3-Large 微调"),
    "vit_b16_pt": ModelSpec(
        "vit_b16_pt", 224, True, "ViT", "ImageNet 预训练 ViT-B/16 微调"),
}

# timm 中的权重名，均为 ImageNet-1k 或 ImageNet-21k→1k 微调版本
TIMM_WEIGHTS: dict[str, str] = {
    "resnet18_pt": "resnet18.a1_in1k",
    "mobilenetv3_pt": "mobilenetv3_large_100.ra_in1k",
    "vit_b16_pt": "vit_base_patch16_224.augreg_in21k_ft_in1k",
}


def _timm_model(key: str, num_classes: int, dropout: float) -> nn.Module:
    """构建 timm 预训练模型，替换分类头并可选加 dropout。"""
    return timm.create_model(
        TIMM_WEIGHTS[key],
        pretrained=True,
        num_classes=num_classes,
        drop_rate=dropout,
    )


_BUILDERS = {
    "simple_cnn": lambda n, d: SimpleCNN(num_classes=n, dropout=d if d > 0 else 0.3),
    "resnet18": lambda n, d: resnet18_cifar(num_classes=n, dropout=d),
    "se_resnet18": lambda n, d: resnet18_cifar(num_classes=n, attention="se", dropout=d),
    "cbam_resnet18": lambda n, d: resnet18_cifar(num_classes=n, attention="cbam", dropout=d),
    "resnet34": lambda n, d: resnet34_cifar(num_classes=n, dropout=d),
    "resnet18_pt": lambda n, d: _timm_model("resnet18_pt", n, d),
    "mobilenetv3_pt": lambda n, d: _timm_model("mobilenetv3_pt", n, d),
    "vit_b16_pt": lambda n, d: _timm_model("vit_b16_pt", n, d),
}


def build_model(name: str, num_classes: int = 10, dropout: float = 0.0) -> nn.Module:
    """按名字构建模型；预训练模型会自动下载 ImageNet 权重。"""
    if name not in _BUILDERS:
        raise KeyError(f"未知模型 {name!r}，可选：{sorted(_BUILDERS)}")
    return _BUILDERS[name](num_classes, dropout)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    params = model.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))


def get_spec(name: str) -> ModelSpec:
    return MODEL_SPECS[name]


__all__ = ["MODEL_SPECS", "ModelSpec", "build_model", "count_parameters", "get_spec"]
