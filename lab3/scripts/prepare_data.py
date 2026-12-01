"""准备 CIFAR-10 数据：下载并转换为 data/cifar10.npz。

官方源（cs.toronto.edu）在国内往往只有几十 KB/s，因此默认走 HuggingFace 镜像
``hf-mirror.com`` 上的 parquet 版本，转换后保存为 npz，后续训练直接读取。

用法：
    python scripts/prepare_data.py                # 走镜像
    python scripts/prepare_data.py --official     # 走 torchvision 官方下载
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
from PIL import Image

MIRROR = "https://hf-mirror.com/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"
CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def download_mirror(data_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从镜像下载 parquet 并解码为 uint8 数组。"""
    import pandas as pd
    import requests

    cache = os.path.join(data_root, "hf_cifar10")
    os.makedirs(cache, exist_ok=True)
    arrays = {}
    for split in ("train", "test"):
        path = os.path.join(cache, f"{split}.parquet")
        if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
            url = MIRROR.format(split=split)
            print(f"下载 {url}")
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with open(path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
        frame = pd.read_parquet(path)
        images = np.stack([
            np.array(Image.open(io.BytesIO(item["bytes"])).convert("RGB"))
            for item in frame["img"]
        ])
        arrays[split] = (images, frame["label"].to_numpy(dtype=np.int64))
        print(f"{split}: {images.shape[0]} 张，形状 {images.shape[1:]}")
    return (*arrays["train"], *arrays["test"])


def download_official(data_root: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """走 torchvision 官方下载（网络好时可用）。"""
    from torchvision.datasets import CIFAR10

    train = CIFAR10(root=data_root, train=True, download=True)
    test = CIFAR10(root=data_root, train=False, download=True)
    x_train = np.transpose(train.data, (0, 2, 3, 1))
    x_test = np.transpose(test.data, (0, 2, 3, 1))
    return x_train, np.array(train.targets), x_test, np.array(test.targets)


def main() -> int:
    parser = argparse.ArgumentParser(description="准备 CIFAR-10 数据集")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--official", action="store_true", help="使用 torchvision 官方下载")
    args = parser.parse_args()

    os.makedirs(args.data_root, exist_ok=True)
    x_train, y_train, x_test, y_test = (
        download_official(args.data_root) if args.official else download_mirror(args.data_root)
    )

    for name, labels in (("train", y_train), ("test", y_test)):
        counts = np.bincount(labels, minlength=10)
        print(f"{name} 类别分布: " + ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts)))

    out = os.path.join(args.data_root, "cifar10.npz")
    np.savez_compressed(out, x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    print(f"已保存 {out}（{os.path.getsize(out) / 1e6:.1f} MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
