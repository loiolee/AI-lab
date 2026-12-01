"""生成报告用的数据集样例图与数据增强对比图。

两张图都是报告的必需项：
    * dataset_samples.png   每类一张，说明任务与类别分布
    * augmentation.png      同一张图在 none/basic/strong 三种策略下的效果

用法：
    python scripts/make_gallery.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from src import plots  # noqa: E402
from src.data import CLASSES, MEAN, STD, build_transforms  # noqa: E402

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")


def denormalize(arr: np.ndarray) -> np.ndarray:
    """把 Normalize 后的 CHW 张量还原成 HWC uint8，否则直接乘 255 颜色会错乱。"""
    arr = np.asarray(arr, dtype=np.float32).transpose(1, 2, 0)
    arr = arr * np.array(STD, dtype=np.float32) + np.array(MEAN, dtype=np.float32)
    return np.clip(arr * 255, 0, 255).astype(np.uint8)


def load_data() -> tuple[np.ndarray, np.ndarray]:
    d = np.load("data/cifar10.npz")
    return d["x_train"], d["y_train"]


def plot_dataset_samples(x: np.ndarray, y: np.ndarray) -> None:
    """每类抽一张，2×5 排列。"""
    plots.setup_style()
    fig, axes = plt.subplots(2, 5, figsize=(9.2, 3.9))
    for c, ax in enumerate(axes.ravel()):
        idx = np.where(y == c)[0][0]
        ax.imshow(x[idx])
        ax.set_title(f"{c}: {CLASSES[c]}", fontsize=9)
        ax.axis("off")
    # 不画总标题：写进报告时标题由 HTML 图注承担，图内再画一次会重复
    fig.tight_layout()
    out = os.path.join(FIGURES, "dataset_samples.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {out}")


def plot_augmentation(x: np.ndarray, y: np.ndarray) -> None:
    """同一张图在三种增强策略下的样子。

    basic  = 随机裁剪 + 水平翻转
    strong = basic + RandAugment(2,9) + RandomErasing
    每列都是同一个 transform 独立采样一次，因此能看出随机性。
    """
    plots.setup_style()
    # 挑一张主体清晰、容易看出翻转与裁切的图
    idx = int(np.where(y == 7)[0][0])      # horse
    raw = Image.fromarray(x[idx])

    panels = [("原图", x[idx])]
    for name in ("basic", "strong"):
        tf = build_transforms(name, 32, train=True)
        for k in range(2):
            panels.append((f"{name} #{k + 1}", denormalize(tf(raw))))

    out = os.path.join(FIGURES, "augmentation.png")
    plots.plot_augmentation_gallery(panels, out, title=None)
    print(f"已保存 {out}")


def main() -> None:
    os.makedirs(FIGURES, exist_ok=True)
    x, y = load_data()
    plot_dataset_samples(x, y)
    plot_augmentation(x, y)


if __name__ == "__main__":
    main()
