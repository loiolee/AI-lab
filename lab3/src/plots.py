"""报告用图表：训练曲线、混淆矩阵、每类准确率、模型对比、误分类样本。

所有图统一中文字体与配色，输出 200 dpi PNG 到 results/figures/。
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

# 中文字体候选（Windows 优先），逐个尝试直到找到可用字体
_CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "DejaVu Sans"]

BLUE, ORANGE, RED, GRAY = "#2E5C8A", "#D98C3F", "#C0392B", "#7F8C8D"


def setup_style() -> None:
    """统一字体、字号与网格风格。"""
    plt.rcParams.update({
        "font.sans-serif": _CJK_FONTS,
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_training_curves(history: dict, path: str, title: str | None = None) -> None:
    """左：损失曲线；右：准确率曲线。标注最佳 epoch 与早停位置。"""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

    axes[0].plot(epochs, history["train_loss"], color=BLUE, label="训练损失")
    axes[0].plot(epochs, history["val_loss"], color=ORANGE, label="验证损失")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("损失曲线")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, history["train_acc"], color=BLUE, label="训练准确率")
    axes[1].plot(epochs, history["val_acc"], color=ORANGE, label="验证准确率")
    best_epoch = history.get("best_epoch", -1)
    best_acc = history.get("best_val_acc", 0.0)
    if best_epoch > 0:
        axes[1].scatter([best_epoch], [best_acc], color=RED, zorder=5, s=28,
                        label=f"最佳 {best_acc:.2%} @ {best_epoch}")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("准确率")
    axes[1].set_title("准确率曲线")
    axes[1].legend(frameon=False, loc="lower right")

    fig.suptitle(title or history.get("config", {}).get("model", ""), y=1.02)
    fig.tight_layout()
    _save(fig, path)


def plot_confusion_matrix(matrix: np.ndarray, classes: tuple[str, ...], path: str,
                          title: str | None = "混淆矩阵", normalize: bool = True) -> None:
    """热力图显示混淆矩阵，格内标注样本数（及行归一化比例）。

    title 传 None 时不画标题——写进报告时标题由 HTML 的图注承担，
    图内再画一次会重复。
    """
    counts = matrix.astype(float)
    row_sum = counts.sum(axis=1, keepdims=True)
    ratio = np.divide(counts, row_sum, out=np.zeros_like(counts), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(ratio, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    if title:
        ax.set_title(title)
    ax.grid(False)

    for i in range(len(classes)):
        for j in range(len(classes)):
            value = ratio[i, j]
            ax.text(j, i, f"{int(counts[i, j])}\n{value:.0%}" if value > 0.005 else "0",
                    ha="center", va="center", fontsize=7,
                    color="white" if value > 0.55 else "#222222")
    # 色标不写文字标签，避免 tight bbox 下被裁切；含义在图注中说明
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    _save(fig, path)


def plot_per_class_accuracy(accuracy: np.ndarray, support: np.ndarray, classes: tuple[str, ...],
                            path: str, title: str = "每类准确率") -> None:
    """横向条形图，虚线为总体准确率。"""
    order = np.argsort(accuracy)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.barh([classes[i] for i in order], accuracy[order], color=BLUE, height=0.62)
    overall = float(np.average(accuracy, weights=support)) if support.sum() else float(accuracy.mean())
    ax.axvline(overall, color=RED, linestyle="--", linewidth=1.2, label=f"总体 {overall:.2%}")
    for bar, value in zip(bars, accuracy[order]):
        ax.text(value + 0.005, bar.get_y() + bar.get_height() / 2, f"{value:.1%}",
                va="center", fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("准确率")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, path)


def plot_model_comparison(records: list[dict], path: str, title: str = "模型对比") -> None:
    """按测试准确率排序的条形图，条上标注参数量。"""
    records = sorted(records, key=lambda r: r["test_acc"])
    labels = [r["name"] for r in records]
    values = [r["test_acc"] for r in records]
    params = [r.get("params", 0) / 1e6 for r in records]

    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(records) + 1.8))
    bars = ax.barh(labels, values, color=BLUE, height=0.6)
    for bar, value, param in zip(bars, values, params):
        ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{value:.2%}  ({param:.1f}M)", va="center", fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, max(values) * 1.18)
    ax.set_xlabel("测试集准确率")
    ax.set_title(title)
    fig.tight_layout()
    _save(fig, path)


def plot_misclassified(images: np.ndarray, preds: np.ndarray, labels: np.ndarray,
                       probs: np.ndarray, classes: tuple[str, ...], path: str,
                       columns: int = 6) -> None:
    """误分类样本网格：标题为「真实 → 预测（置信度）」。"""
    n = len(images)
    rows = int(np.ceil(n / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 1.35, rows * 1.75))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, image, pred, label, prob in zip(axes, images, preds, labels, probs):
        ax.imshow(image)
        ax.set_title(f"{classes[label]}→{classes[pred]}\n{prob:.0%}", fontsize=6.5, pad=3)
    fig.suptitle("误分类样本（真实 → 预测，置信度）", y=1.0)
    fig.tight_layout(h_pad=0.9)
    _save(fig, path)


def plot_augmentation_gallery(panels: list[tuple[str, np.ndarray]], path: str,
                              title: str | None = "不同增强策略对比") -> None:
    """把同一张图在不同增强下的结果并排展示。panels 为 [(标签, HxWx3 uint8)]。

    title 传 None 时不画总标题，由报告图注承担。
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.2))
    axes = np.atleast_1d(axes)
    for ax, (label, image) in zip(axes, panels):
        ax.imshow(image)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    if title:
        fig.suptitle(title, y=1.04)
    fig.tight_layout()
    _save(fig, path)


def plot_ablation(records: list[dict], path: str, metric: str = "test_acc",
                  title: str = "消融实验", baseline: str | None = None) -> None:
    """消融对比：以基准变体为 0 画差值条形图。

    直接画绝对准确率时纵轴需要从 80% 起，会放大微小差异；
    改画相对基准的百分点差值，零点即基准，读起来不会误导。
    """
    values = {r["name"]: r[metric] for r in records}
    base_name = baseline or max(values, key=values.get)
    base_value = values[base_name]

    order = sorted(values, key=lambda k: values[k])
    deltas = [(values[k] - base_value) * 100 for k in order]
    colors = [BLUE if d > 0.05 else (RED if d < -0.05 else GRAY) for d in deltas]

    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(order) + 1.7))
    bars = ax.barh(order, deltas, color=colors, height=0.58)
    ax.axvline(0, color="#333333", linewidth=1.0)
    for bar, delta in zip(bars, deltas):
        offset = 0.06 if delta >= 0 else -0.06
        ax.text(delta + offset, bar.get_y() + bar.get_height() / 2,
                f"{delta:+.2f} pt", va="center",
                ha="left" if delta >= 0 else "right", fontsize=8.5)
    ax.set_xlabel(f"相对 {base_name} 的测试准确率差值（百分点）")
    ax.set_title(f"{title}（基准 {base_name} = {base_value:.2%}）")
    limit = max(abs(min(deltas)), abs(max(deltas))) * 1.45 + 0.3
    ax.set_xlim(-limit, limit)
    fig.tight_layout()
    _save(fig, path)


# 导入本模块即应用样式，避免各处绘图忘记调用 setup_style 导致中文变成方框
setup_style()
