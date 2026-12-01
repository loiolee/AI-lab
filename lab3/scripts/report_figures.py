"""生成报告专用的两张汇总图：TTA 增益对比、融合策略对比。

数据全部从已有结果文件读取，不重算、不手抄：
    * TTA      ← results/<exp>/test_metrics{,_tta}.json
    * 融合     ← results/ensemble.json、results/stacking.json

用法：
    python scripts/report_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402

from src import plots  # noqa: E402

RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")

# 按测试准确率从高到低，图例顺序稳定
TTA_EXPS = ["vit_b16_long", "vit_b16_pt", "mobilenetv3_pt", "resnet18_pt",
            "resnet18_strong", "resnet18", "simple_cnn"]


def load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tta_accuracy(exp: str) -> float | None:
    """取某实验的 TTA 准确率。

    优先读 test_metrics_tta.json；tta_eval.py 生成的实验只有 predictions_tta.npz，
    这种情况直接从预测文件算，避免图里漏掉新实验。
    """
    meta = load_json(os.path.join(RESULTS, exp, "test_metrics_tta.json"))
    if meta is not None:
        return meta["overall_accuracy"]
    pred_path = os.path.join(RESULTS, exp, "predictions_tta.npz")
    if not os.path.exists(pred_path):
        return None
    d = np.load(pred_path)
    return float((d["preds"] == d["targets"]).mean())


def plot_tta() -> None:
    """左右两个面板：绝对准确率分组条形图 + 增益折线。"""
    plots.setup_style()
    names, base, tta = [], [], []
    for exp in TTA_EXPS:
        b = load_json(os.path.join(RESULTS, exp, "test_metrics.json"))
        t = tta_accuracy(exp)
        if b is None or t is None:
            continue
        names.append(exp)
        base.append(b["overall_accuracy"] * 100)
        tta.append(t * 100)

    if not names:
        print("没有可用的 TTA 结果")
        return

    x = np.arange(len(names))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.2),
                             gridspec_kw={"width_ratios": [1.7, 1]})

    ax = axes[0]
    ax.bar(x - w / 2, base, w, label="原始", color="#9aa7b8", edgecolor="white", linewidth=0.6)
    ax.bar(x + w / 2, tta, w, label="+TTA", color="#2f6fb3", edgecolor="white", linewidth=0.6)
    for i, (b, t) in enumerate(zip(base, tta)):
        ax.text(i - w / 2, b + 0.06, f"{b:.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i + w / 2, t + 0.06, f"{t:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontsize=7.8)
    ax.set_ylim(min(base) - 1.2, max(tta) + 1.1)
    ax.set_ylabel("测试准确率 (%)")
    ax.set_title("测试时增强前后的准确率")
    # 图例放到图外上方，避免压住最高的柱子
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))

    ax = axes[1]
    gains = [t - b for b, t in zip(base, tta)]
    ax.barh(np.arange(len(names)), gains, color="#c0504d",
            edgecolor="white", linewidth=0.6, height=0.6)
    for i, g in enumerate(gains):
        ax.text(g + 0.02, i, f"+{g:.2f}", va="center", fontsize=7.6)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("准确率提升 (pt)")
    ax.set_title("TTA 增益（基线越弱收益越大）")
    ax.set_xlim(0, max(gains) * 1.25)

    fig.tight_layout()
    out = os.path.join(FIGURES, "tta_comparison.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存 {out}")


def plot_ensemble() -> None:
    """单模型最佳、等权、贪心、stacking 的横向对比。"""
    ens = load_json(os.path.join(RESULTS, "ensemble.json"))
    stk = load_json(os.path.join(RESULTS, "stacking.json"))
    if ens is None:
        print("缺少 ensemble.json，跳过融合图")
        return

    plots.setup_style()
    labels, values, colors = [], [], []

    best_single = max(ens["members"].values())
    best_name = max(ens["members"], key=ens["members"].get)
    labels.append(f"最强单模型\n({best_name})")
    values.append(best_single * 100)
    colors.append("#9aa7b8")

    strat = ens.get("strategies", {})
    if "equal" in strat:
        labels.append("等权平均")
        values.append(strat["equal"]["acc"] * 100)
        colors.append("#7fa8d4")
    if "greedy" in strat:
        labels.append("验证集贪心\n(2 模型)")
        values.append(strat["greedy"]["acc"] * 100)
        colors.append("#3f7fbf")
    if stk is not None:
        labels.append("stacking\n(5 模型)")
        values.append(stk["stacking_test_acc"] * 100)
        colors.append("#1f4e79")

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    bars = ax.bar(np.arange(len(labels)), values, 0.55, color=colors,
                  edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(min(values) - 0.35, max(values) + 0.22)
    ax.set_ylabel("测试准确率 (%)")
    ax.set_title("融合策略对比（均带 TTA，权重在验证集上选）")

    fig.tight_layout()
    out = os.path.join(FIGURES, "ensemble_comparison.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"已保存 {out}")


def main() -> None:
    os.makedirs(FIGURES, exist_ok=True)
    plot_tta()
    plot_ensemble()


if __name__ == "__main__":
    main()
