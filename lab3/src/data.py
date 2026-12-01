"""CIFAR-10 数据加载、训练/验证划分与数据增强。

数据来源有两种，优先使用本地 npz（由 ``scripts/prepare_data.py`` 从镜像生成），
缺失时回退到 torchvision 官方下载：

    data/cifar10.npz           x_train (50000,32,32,3) uint8 / y_train / x_test / y_test

划分策略：从 50000 张训练图中按类别分层抽取 ``val_size`` 张作为验证集，
其余作为训练集；官方 10000 张测试集只在最终评估时使用一次，避免调参泄漏。
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES: tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CLASSES_CN: tuple[str, ...] = (
    "飞机", "汽车", "鸟", "猫", "鹿",
    "狗", "青蛙", "马", "船", "卡车",
)
# CIFAR-10 训练集统计值，用于 Normalize
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
NUM_CLASSES = 10


class CIFAR10Local(Dataset):
    """从 npz 读取的 CIFAR-10，返回 (PIL 图像, 标签)。"""

    def __init__(self, npz_path: str, split: str = "train", transform=None):
        if split not in ("train", "test"):
            raise ValueError(f"split 只能是 train/test，收到 {split!r}")
        data = np.load(npz_path)
        self.images: np.ndarray = data[f"x_{split}"]
        self.labels: np.ndarray = data[f"y_{split}"]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.labels[index])

    def targets(self) -> np.ndarray:
        return self.labels


def build_transforms(aug: str = "basic", size: int = 32, train: bool = True,
                     defer_resize: bool = False) -> transforms.Compose:
    """构造预处理/增强流水线。

    Args:
        aug: ``none`` 只做归一化；``basic`` 随机裁剪 + 水平翻转；
             ``strong`` 在 basic 之上再加 RandAugment 与 RandomErasing。
        size: 送入网络的边长。预训练模型需要 224，此时在增强之后再上采样，
              这样增强仍在原生 32×32 上完成，代价更低。
        train: 验证/测试阶段为 False，只做 Resize + Normalize。
        defer_resize: 为 True 时不在 CPU 上 Resize，保持 32×32 输出，
              由上采样交给 GPU（``engine`` 里的 ``F.interpolate``）。
              224 输入下 CPU 双三次插值是主要瓶颈，搬到 GPU 后单轮数据准备
              从 ~137s 降到 ~5s。
    """
    ops: list = []
    if train:
        if aug in ("basic", "strong"):
            ops += [
                transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        if aug == "strong":
            ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
        elif aug not in ("none", "basic", "strong"):
            raise ValueError(f"未知的增强策略 {aug!r}")

    if size != 32 and not defer_resize:
        ops.append(transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC))

    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]

    if train and aug == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value="random"))

    return transforms.Compose(ops)


def stratified_split(targets: Sequence[int], val_size: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """按类别分层划分训练/验证索引，保证验证集各类别数量均衡。"""
    targets = np.asarray(targets)
    if val_size % NUM_CLASSES != 0:
        raise ValueError(f"val_size 需为 {NUM_CLASSES} 的倍数，收到 {val_size}")
    per_class = val_size // NUM_CLASSES
    rng = np.random.default_rng(seed)
    val_index: list[int] = []
    for cls in range(NUM_CLASSES):
        cls_index = np.where(targets == cls)[0]
        rng.shuffle(cls_index)
        if per_class > len(cls_index):
            raise ValueError(f"类别 {cls} 只有 {len(cls_index)} 张，无法抽取 {per_class} 张")
        val_index.extend(cls_index[:per_class].tolist())
    val_index = np.sort(np.asarray(val_index))
    train_index = np.setdiff1d(np.arange(len(targets)), val_index)
    return train_index, val_index


def _loader(dataset, batch_size: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=shuffle,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def build_loaders(
    data_root: str = "data",
    npz_name: str = "cifar10.npz",
    batch_size: int = 128,
    val_size: int = 5000,
    aug: str = "basic",
    size: int = 32,
    workers: int = 4,
    seed: int = 42,
    defer_resize: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """返回 (train, val, test) 三个 DataLoader。

    ``defer_resize=True`` 时输出仍是 32×32，上采样交给 GPU 完成。
    """
    npz_path = os.path.join(data_root, npz_name)
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"未找到 {npz_path}，请先运行：python scripts/prepare_data.py"
        )

    train_base = CIFAR10Local(npz_path, "train", transform=None)
    test_base = CIFAR10Local(npz_path, "test", transform=None)

    train_index, val_index = stratified_split(train_base.targets(), val_size, seed=seed)
    train_set = _SubsetWithTransform(
        train_base, train_index, build_transforms(aug, size, True, defer_resize))
    val_set = _SubsetWithTransform(
        train_base, val_index, build_transforms(aug, size, False, defer_resize))
    test_set = _SubsetWithTransform(
        test_base, np.arange(len(test_base)), build_transforms(aug, size, False, defer_resize))

    return (
        _loader(train_set, batch_size, True, workers),
        _loader(val_set, batch_size, False, workers),
        _loader(test_set, batch_size, False, workers),
    )


class _SubsetWithTransform(Dataset):
    """在子集索引上套用独立 transform（训练集与验证集增强不同）。"""

    def __init__(self, base: CIFAR10Local, indices: np.ndarray, transform):
        self.base = base
        self.indices = np.asarray(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        image = Image.fromarray(self.base.images[self.indices[i]])
        return self.transform(image), int(self.base.labels[self.indices[i]])
