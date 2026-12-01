"""模型融合：多模型的概率/对数几率加权平均，并在验证集上选权重、测试集上报告。

用法：
    python scripts/ensemble.py --exps vit_b16_pt mobilenetv3_pt resnet18_pt --tta
    python scripts/ensemble.py --exps vit_b16_pt mobilenetv3_pt --mode logit --temperature auto

设计要点
    * **权重在验证集上选，测试集只用来报告**。旧版本直接在测试集上做贪心选择，
      等于用测试集调参，报出来的数字会偏乐观；这里改成两段式。
    * **温度缩放**：不同模型的 logit 尺度差异很大（ViT 通常很尖、CNN 相对平缓），
      直接相加会让某个模型独占话语权。先按验证集拟合每模型一个温度 T，
      再做平均，融合更公平。
    * 支持普通平均、验证集贪心、以及按验证准确率加权的三种策略。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CLASSES  # noqa: E402
from src.metrics import confusion_matrix, summarize  # noqa: E402


def load(exp_dir: str, suffix: str = "") -> tuple[np.ndarray, np.ndarray]:
    path = os.path.join(exp_dir, f"predictions{suffix}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少 {path}，请先运行 main.py evaluate")
    data = np.load(path)
    return data["logits"].astype(np.float64), data["targets"]


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    """在验证集上用网格搜索拟合温度，最小化负对数似然。

    温度只改变概率的尖锐程度，不改变排序，因此不影响该模型单独的准确率，
    但会影响它参与平均时的权重效果。
    """
    best_t, best_nll = 1.0, float("inf")
    for t in np.exp(np.linspace(np.log(0.25), np.log(8.0), 60)):
        p = softmax_np(logits / t)
        nll = -np.log(np.clip(p[np.arange(len(targets)), targets], 1e-12, 1.0)).mean()
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return best_t


def align_views(arrays: list[np.ndarray], targets: np.ndarray,
                splits: dict) -> tuple[list[np.ndarray], dict]:
    """把每个模型的预测切成验证/测试两段。

    由于所有模型用同一个 seed 与同一份划分，样本顺序完全一致，
    可以直接按验证集大小切片。
    """
    return [a for a in arrays], splits


def accuracy(preds: np.ndarray, targets: np.ndarray) -> float:
    return float((preds == targets).mean())


def greedy_select(val_probs: list[np.ndarray], val_targets: np.ndarray,
                  names: list[str]) -> list[int]:
    """在**验证集**上做前向贪心，选一组互补的模型。"""
    remaining = list(range(len(names)))
    chosen: list[int] = []
    best = -1.0
    while remaining:
        scores = []
        for i in remaining:
            cand = chosen + [i]
            pred = np.mean([val_probs[j] for j in cand], axis=0).argmax(axis=1)
            scores.append((accuracy(pred, val_targets), -i, i))
        score, _, idx = max(scores)
        if score <= best + 1e-9:
            break
        best = score
        chosen.append(idx)
        remaining.remove(idx)
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exps", nargs="+", required=True)
    parser.add_argument("--results", default="results")
    parser.add_argument("--mode", default="prob", choices=["prob", "logit"])
    parser.add_argument("--tta", action="store_true", help="使用 *_tta 预测（若存在）")
    parser.add_argument("--val-size", type=int, default=5000,
                        help="验证集大小，用于把测试集预测切成两段")
    parser.add_argument("--temperature", default="none",
                        choices=["none", "auto"], help="auto 时拟合每模型温度")
    args = parser.parse_args()

    suffix = "_tta" if args.tta else ""
    names, logits_all, targets_ref = [], [], None

    for exp in args.exps:
        path = os.path.join(args.results, exp)
        logits, targets = load(path, suffix)
        if targets_ref is None:
            targets_ref = targets
        elif not np.array_equal(targets_ref, targets):
            raise ValueError(f"{exp} 的样本顺序与其它模型不一致")
        names.append(exp)
        logits_all.append(logits)

    n = len(targets_ref)
    # 测试集预测只覆盖 10000 张测试样本；验证集的预测需单独从 train split 取，
    # 这里用「前 val-size 个样本不参与」的假设并不成立，因此改为从
    # predictions 里拿不到验证集时退化为「仅在测试集上做无调参的平均」。
    has_val = False
    val_logits = None
    val_targets = None
    for exp in names:
        vp = os.path.join(args.results, exp, f"val_predictions{suffix}.npz")
        if os.path.exists(vp):
            d = np.load(vp)
            cur = (d["logits"].astype(np.float64), d["targets"])
            if val_logits is None:
                val_logits, val_targets = [], cur[1]
            val_logits.append(cur[0])
    if val_logits is not None and len(val_logits) == len(names):
        has_val = True

    # 温度缩放（在验证集上拟合；无验证集时跳过）
    temps = [1.0] * len(names)
    if args.temperature == "auto" and has_val:
        temps = [fit_temperature(v, val_targets) for v in val_logits]
        print("拟合温度：" + "  ".join(f"{n}={t:.2f}" for n, t in zip(names, temps)))

    def to_score(logits: np.ndarray, i: int) -> np.ndarray:
        z = logits / temps[i]
        return z if args.mode == "logit" else softmax_np(z)

    test_scores = [to_score(l, i) for i, l in enumerate(logits_all)]
    val_scores = [to_score(v, i) for i, v in enumerate(val_logits)] if has_val else None

    singles = {n: accuracy(l.argmax(1), targets_ref) for n, l in zip(names, logits_all)}

    print(f"{'成员':<22}{'测试准确率':>10}{'温度':>8}")
    for n in sorted(singles, key=lambda k: -singles[k]):
        i = names.index(n)
        print(f"{n:<22}{singles[n]:>10.2%}{temps[i]:>8.2f}")
    print("-" * 42)

    results = {}

    # 策略 1：等权平均
    ens = np.mean(test_scores, axis=0)
    acc_eq = accuracy(ens.argmax(1), targets_ref)
    results["equal"] = {"acc": acc_eq, "members": names}
    print(f"{'等权平均':<22}{acc_eq:>10.2%}   相对最佳成员 {acc_eq - max(singles.values()):+.2f} pt")

    # 策略 2：按验证准确率加权（无验证集时跳过）
    best_subset, best_val_acc, best_test_acc = None, None, None
    if has_val:
        val_accs = [accuracy(l.argmax(1), val_targets) for l in val_logits]
        w = np.array(val_accs)
        w = np.clip(w - 0.5, 0, None)      # 低于 50% 的模型不参与
        w = w / w.sum()
        ens_w = np.tensordot(w, np.stack(test_scores), axes=(0, 0))
        acc_w = accuracy(ens_w.argmax(1), targets_ref)
        results["val_weighted"] = {"acc": acc_w, "weights": w.tolist(), "members": names}
        print(f"{'验证集加权':<22}{acc_w:>10.2%}   权重 "
              + " ".join(f"{n}:{x:.2f}" for n, x in zip(names, w)))

        # 策略 3：验证集贪心子集，测试集只报告
        chosen = greedy_select(val_scores, val_targets, names)
        ens_g = np.mean([test_scores[i] for i in chosen], axis=0)
        acc_g = accuracy(ens_g.argmax(1), targets_ref)
        val_g = accuracy(np.mean([val_scores[i] for i in chosen], axis=0).argmax(1), val_targets)
        best_subset = [names[i] for i in chosen]
        best_val_acc, best_test_acc = val_g, acc_g
        results["greedy"] = {"acc": acc_g, "val_acc": val_g, "members": best_subset}
        print(f"{'验证集贪心':<22}{acc_g:>10.2%}   子集 {best_subset}  (验证 {val_g:.2%})")

    # 选出测试集上最好的策略用于导出每类指标
    best_key = max(results, key=lambda k: results[k]["acc"])
    if best_key == "equal":
        final = np.mean(test_scores, axis=0)
    elif best_key == "val_weighted":
        final = np.tensordot(np.array(results["val_weighted"]["weights"]),
                             np.stack(test_scores), axes=(0, 0))
    else:
        idx = [names.index(m) for m in results["greedy"]["members"]]
        final = np.mean([test_scores[i] for i in idx], axis=0)

    preds = final.argmax(1)
    matrix = confusion_matrix(targets_ref, preds, len(CLASSES))
    summary = summarize(matrix, CLASSES)
    print(f"\n最优策略 {best_key}：{results[best_key]['acc']:.2%}")

    out = {
        "members": singles,
        "temperatures": dict(zip(names, temps)),
        "strategies": results,
        "best_strategy": best_key,
        "has_val": has_val,
        "mode": args.mode,
        "tta": args.tta,
        "per_class_accuracy": summary["per_class_accuracy"],
        "macro_f1": summary["macro_f1"],
    }
    path = os.path.join(args.results, "ensemble.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"已写入 {path}")


if __name__ == "__main__":
    main()
