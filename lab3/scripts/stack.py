"""堆叠融合（stacking）：用验证集训练元分类器来组合各模型的预测。

简单平均只给每个模型固定权重，且对「谁在哪些样本上更可信」一无所知。
stacking 把各模型的输出当作特征，学一个映射，能利用模型间的置信度差异。

流程（严格避免测试集泄漏）：
    1. 用各模型在**验证集**上的 logits 作为特征，训练多项逻辑回归；
    2. 在验证集上做 K 折交叉验证，估计 stacking 的真实水平；
    3. 用全量验证集重训，在**测试集**上只评估一次。

特征两种可选：
    prob  各模型 softmax 概率（0~1，尺度统一）
    logit 各模型原始 logits（信息更全，但尺度差异大，需标准化）

用法：
    python scripts/stack.py --exps vit_b16_long mobilenetv3_pt --tta
    python scripts/stack.py --exps vit_b16_long vit_b16_pt mobilenetv3_pt --tta --feat logit
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CLASSES  # noqa: E402
from src.metrics import confusion_matrix, summarize  # noqa: E402


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(y), n))
    out[np.arange(len(y)), y] = 1.0
    return out


class SoftmaxRegression:
    """多项逻辑回归，纯 numpy 实现（环境里没有 sklearn）。

    L2 正则是必须的：特征维度是「模型数×10」，验证集只有 5000 张，
    不加正则会直接把验证集记住。
    """

    def __init__(self, n_classes: int = 10, l2: float = 1e-3,
                 lr: float = 0.5, epochs: int = 400):
        self.n_classes = n_classes
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
        return (X - self.mu) / self.sd

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        X = self._standardize(X, fit=True)
        n, d = X.shape
        Y = one_hot(y, self.n_classes)
        self.W = np.zeros((d, self.n_classes))
        self.b = np.zeros(self.n_classes)
        # 全批量梯度下降：5000×90 的规模，几百轮就收敛，不需要 mini-batch
        for _ in range(self.epochs):
            P = softmax(X @ self.W + self.b)
            diff = (P - Y) / n
            self.W -= self.lr * (X.T @ diff + self.l2 * self.W)
            self.b -= self.lr * diff.sum(axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._standardize(X)
        return (X @ self.W + self.b).argmax(axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = self._standardize(X)
        return softmax(X @ self.W + self.b)


def load_pair(exp_dir: str, suffix: str, feat: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 (测试特征, 测试标签, 验证特征, 验证标签)。"""
    tp = os.path.join(exp_dir, f"predictions{suffix}.npz")
    vp = os.path.join(exp_dir, f"val_predictions{suffix}.npz")
    if not os.path.exists(vp):
        raise FileNotFoundError(f"{vp} 不存在，请先跑 tta_eval.py --force-dump")
    t, v = np.load(tp), np.load(vp)

    def feat_of(d):
        z = d["logits"].astype(np.float64)
        return z if feat == "logit" else softmax(z)

    return feat_of(t), t["targets"], feat_of(v), v["targets"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--feat", default="prob", choices=["prob", "logit"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--l2", type=float, default=1e-3)
    args = ap.parse_args()

    suffix = "_tta" if args.tta else ""
    Xt, Xv, yt, yv = [], [], None, None
    names = []
    for exp in args.exps:
        f_t, t_t, f_v, t_v = load_pair(os.path.join(args.results, exp), suffix, args.feat)
        if yt is None:
            yt, yv = t_t, t_v
        names.append(exp)
        Xt.append(f_t)
        Xv.append(f_v)

    Xt = np.concatenate(Xt, axis=1)
    Xv = np.concatenate(Xv, axis=1)
    print(f"特征维度 {Xv.shape[1]}（{len(names)} 个模型 × 10 类），"
          f"验证集 {len(yv)} 张，测试集 {len(yt)} 张")

    # 单模型与简单平均的对照
    print(f"\n{'方案':<26}{'验证集':>9}{'测试集':>9}")
    for i, n in enumerate(names):
        col = slice(i * 10, (i + 1) * 10)
        print(f"{n:<26}{np.mean(Xv[:, col].argmax(1) == yv):>9.2%}"
              f"{np.mean(Xt[:, col].argmax(1) == yt):>9.2%}")
    m = len(names)
    eq_v = np.mean([Xv[:, i * 10:(i + 1) * 10] for i in range(m)], axis=0)
    eq_t = np.mean([Xt[:, i * 10:(i + 1) * 10] for i in range(m)], axis=0)
    eq_va = np.mean(eq_v.argmax(1) == yv)
    eq_ta = np.mean(eq_t.argmax(1) == yt)
    print(f"{'等权平均':<26}{eq_va:>9.2%}{eq_ta:>9.2%}")

    # K 折交叉验证估计 stacking 的真实水平（只在验证集内部做）
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(yv))
    folds = np.array_split(idx, args.folds)
    cv_acc = []
    for k in range(args.folds):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
        clf = SoftmaxRegression(l2=args.l2).fit(Xv[tr], yv[tr])
        cv_acc.append(np.mean(clf.predict(Xv[te]) == yv[te]))
    cv_mean, cv_std = float(np.mean(cv_acc)), float(np.std(cv_acc))
    print(f"{'stacking（5 折 CV）':<26}{cv_mean:>9.2%}  ±{cv_std:.2%}")

    # 全量验证集重训，测试集只评估一次
    clf = SoftmaxRegression(l2=args.l2).fit(Xv, yv)
    stack_ta = np.mean(clf.predict(Xt) == yt)
    stack_va = np.mean(clf.predict(Xv) == yv)
    print(f"{'stacking（测试集）':<26}{stack_va:>9.2%}{stack_ta:>9.2%}")

    preds = clf.predict(Xt)
    matrix = confusion_matrix(yt, preds, len(CLASSES))
    summary = summarize(matrix, CLASSES)

    # 报告最终结论用这张混淆矩阵，和 predictions 一起落盘，方便复算
    # title 传 None：报告里标题由图注承担，图内不再重复
    from src import plots
    plots.plot_confusion_matrix(
        matrix, CLASSES,
        os.path.join(args.results, "stacking_confusion_matrix.png"),
        title=None)
    np.savez_compressed(os.path.join(args.results, "stacking_predictions.npz"),
                        logits=clf.predict_proba(Xt), targets=yt, preds=preds)

    best_simple = max(eq_ta, max(np.mean(Xt[:, i * 10:(i + 1) * 10].argmax(1) == yt)
                                 for i in range(m)))
    print(f"\nstacking 相对最优简单方案：{(stack_ta - best_simple) * 100:+.2f} pt")
    print(f"宏 F1 {summary['macro_f1']:.4f}")
    print("每类准确率：")
    for c in CLASSES:
        print(f"  {c:11s} {summary['per_class_accuracy'][c]:.1%}")

    out = {
        "members": names,
        "feat": args.feat,
        "tta": args.tta,
        "stacking_cv_acc": cv_mean,
        "stacking_cv_std": cv_std,
        "stacking_test_acc": float(stack_ta),
        "equal_avg_test_acc": float(eq_ta),
        "per_class_accuracy": summary["per_class_accuracy"],
        "macro_f1": summary["macro_f1"],
    }
    path = os.path.join(args.results, "stacking.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {path}")


if __name__ == "__main__":
    main()
