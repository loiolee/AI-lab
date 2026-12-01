"""评估指标：混淆矩阵、每类准确率、Top-k 准确率。"""

from __future__ import annotations

import numpy as np
import torch


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """行 = 真实类别，列 = 预测类别，元素为样本数。"""
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def per_class_accuracy(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (每类准确率, 每类样本数)；某类无样本时准确率记为 0。"""
    support = matrix.sum(axis=1)
    correct = np.diag(matrix)
    accuracy = np.divide(correct, support, out=np.zeros(len(support), dtype=float), where=support > 0)
    return accuracy, support


def overall_accuracy(matrix: np.ndarray) -> float:
    total = matrix.sum()
    return float(np.trace(matrix) / total) if total else 0.0


def macro_f1(matrix: np.ndarray) -> float:
    """宏平均 F1，用于观察类别不均衡下的表现（CIFAR-10 为均衡数据，主要作参考）。"""
    tp = np.diag(matrix).astype(float)
    fp = matrix.sum(axis=0) - tp
    fn = matrix.sum(axis=1) - tp
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return float(np.mean(f1))


def topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """Top-k 命中率，衡量「正确答案是否在模型的前 k 个候选里」。"""
    _, pred = logits.topk(k, dim=1)
    correct = pred.eq(targets.view(-1, 1)).any(dim=1).float().sum().item()
    return correct / targets.size(0)


def summarize(matrix: np.ndarray, class_names: tuple[str, ...]) -> dict:
    """汇总总准确率、每类准确率与宏 F1，供保存 JSON 与打印。"""
    accuracy, support = per_class_accuracy(matrix)
    return {
        "overall_accuracy": overall_accuracy(matrix),
        "macro_f1": macro_f1(matrix),
        "per_class_accuracy": {name: float(a) for name, a in zip(class_names, accuracy)},
        "per_class_support": {name: int(s) for name, s in zip(class_names, support)},
    }
