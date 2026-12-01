"""CIFAR-10 图像分类实验主入口。

常用命令：
    python main.py train --model resnet18 --epochs 100
    python main.py evaluate --exp results/resnet18
    python main.py compare --exps resnet18 se_resnet18 simple_cnn
    python main.py gradcam --exp results/se_resnet18
    python main.py all                      # 按预设队列跑完整实验
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

from src import plots
from src.data import CLASSES, CLASSES_CN, build_loaders, build_transforms
from src.engine import (TrainConfig, evaluate, evaluate_tta, fit, load_checkpoint,
                        seed_everything)
from src.metrics import confusion_matrix, per_class_accuracy, summarize, topk_accuracy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS = "results"
FIGURES = os.path.join(RESULTS, "figures")


# --------------------------------------------------------------------------- 训练
def cmd_train(args) -> None:
    cfg = TrainConfig(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        warmup_epochs=args.warmup,
        label_smoothing=args.label_smoothing,
        aug=args.aug,
        mixup_alpha=args.mixup,
        cutmix_alpha=args.cutmix,
        dropout=args.dropout,
        patience=args.patience,
        dtype=args.dtype,
        channels_last=args.channels_last,
        ema=args.ema,
        workers=args.workers,
        seed=args.seed,
        tag=args.tag,
    )
    history = fit(cfg, data_root=args.data_root, out_dir=RESULTS)
    plots.plot_training_curves(
        history,
        os.path.join(RESULTS, cfg.name, "training_curves.png"),
        title=f"{cfg.name} 训练过程",
    )
    if args.evaluate:
        cmd_evaluate(argparse.Namespace(exp=os.path.join(RESULTS, cfg.name),
                                        data_root=args.data_root, workers=args.workers))


# --------------------------------------------------------------------------- 评估
@torch.no_grad()
def cmd_evaluate(args) -> dict:
    exp_dir = args.exp.rstrip("/\\")
    model, ckpt = load_checkpoint(exp_dir, DEVICE)
    cfg = ckpt["config"]
    size = 224 if cfg["model"].endswith("_pt") else 32

    _, _, test_loader = build_loaders(
        data_root=args.data_root, batch_size=256, aug="none", size=size,
        workers=args.workers, seed=cfg.get("seed", 42), defer_resize=size != 32,
    )
    use_tta = getattr(args, "tta", False)
    evaluator = evaluate_tta if use_tta else evaluate
    result = evaluator(model, test_loader, torch.nn.CrossEntropyLoss(), DEVICE, resize_to=size)
    logits, targets = result["logits"], result["targets"]
    preds = logits.argmax(dim=1).numpy()
    y_true = targets.numpy()

    matrix = confusion_matrix(y_true, preds, len(CLASSES))
    summary = summarize(matrix, CLASSES)
    summary.update({
        "model": cfg["model"],
        "top5_accuracy": topk_accuracy(logits, targets, k=5),
        "test_loss": result["loss"],
        "best_val_acc": ckpt.get("best_val_acc"),
        "config": cfg,
    })

    suffix = "_tta" if use_tta else ""
    with open(os.path.join(exp_dir, f"test_metrics{suffix}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    np.savez_compressed(os.path.join(exp_dir, f"predictions{suffix}.npz"),
                        logits=logits.numpy(), targets=y_true, preds=preds)

    # 保存验证集预测：模型融合要在验证集上选权重，不能在测试集上调参。
    # 验证集只有 5000 张，多跑一次前向的代价可以忽略。
    _, val_loader, _ = build_loaders(
        data_root=args.data_root, batch_size=256, aug="none", size=size,
        workers=args.workers, seed=cfg.get("seed", 42), defer_resize=size != 32,
    )
    val_result = evaluator(model, val_loader, torch.nn.CrossEntropyLoss(), DEVICE, resize_to=size)
    np.savez_compressed(os.path.join(exp_dir, f"val_predictions{suffix}.npz"),
                        logits=val_result["logits"].numpy(),
                        targets=val_result["targets"].numpy(),
                        preds=val_result["logits"].argmax(dim=1).numpy())

    accuracy, support = per_class_accuracy(matrix)
    name = cfg.get("tag") or cfg["model"]
    tag = "（TTA）" if use_tta else ""
    plots.plot_confusion_matrix(matrix, CLASSES, os.path.join(exp_dir, f"confusion_matrix{suffix}.png"),
                                title=f"{name}{tag} 混淆矩阵（总体 {summary['overall_accuracy']:.2%}）")
    plots.plot_per_class_accuracy(accuracy, support, CLASSES,
                                  os.path.join(exp_dir, f"per_class_accuracy{suffix}.png"),
                                  title=f"{name}{tag} 每类准确率")

    print(f"[{name}]{tag} 测试集总体准确率 {summary['overall_accuracy']:.4f}，"
          f"Top-5 {summary['top5_accuracy']:.4f}，宏 F1 {summary['macro_f1']:.4f}")
    for cls, acc in summary["per_class_accuracy"].items():
        print(f"    {cls:11s} {acc:.4f}")
    return summary


# --------------------------------------------------------------------------- 对比
def cmd_compare(args) -> None:
    records = []
    for exp in args.exps:
        path = os.path.join(RESULTS, exp, "test_metrics.json")
        if not os.path.exists(path):
            print(f"跳过 {exp}：缺少 {path}")
            continue
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        history_path = os.path.join(RESULTS, exp, "history.json")
        params = 0
        if os.path.exists(history_path):
            with open(history_path, encoding="utf-8") as f:
                params = json.load(f).get("num_params", 0)
        records.append({
            "name": exp,
            "test_acc": metrics["overall_accuracy"],
            "top5": metrics["top5_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "params": params,
            "model": metrics.get("model", exp),
        })

    if not records:
        print("没有可对比的结果")
        return
    os.makedirs(FIGURES, exist_ok=True)
    plots.plot_model_comparison(records, os.path.join(FIGURES, "model_comparison.png"))
    with open(os.path.join(RESULTS, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    print(f"{'实验':<18}{'测试准确率':>10}{'Top-5':>9}{'宏F1':>8}{'参数量':>10}")
    for r in sorted(records, key=lambda x: -x["test_acc"]):
        print(f"{r['name']:<18}{r['test_acc']:>10.2%}{r['top5']:>9.2%}"
              f"{r['macro_f1']:>8.2%}{r['params'] / 1e6:>9.2f}M")


# --------------------------------------------------------------------------- 误分类分析
def cmd_misclassified(args) -> None:
    exp_dir = args.exp.rstrip("/\\")
    data = np.load(os.path.join(exp_dir, "predictions.npz"))
    preds, targets = data["preds"], data["targets"]
    wrong = np.where(preds != targets)[0]

    _, _, test_loader = build_loaders(data_root=args.data_root, batch_size=256,
                                      aug="none", size=args.size, workers=0, seed=42)
    images = torch.cat([batch[0] for batch in test_loader]).numpy()
    mean = np.array([0.4914, 0.4822, 0.4465])
    std = np.array([0.2470, 0.2435, 0.2616])
    images = np.clip((images.transpose(0, 2, 3, 1) * std + mean) * 255, 0, 255).astype(np.uint8)

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(wrong, size=min(args.num, len(wrong)), replace=False)
    probs = torch.softmax(torch.from_numpy(data["logits"]), dim=1).numpy()
    plots.plot_misclassified(images[chosen], preds[chosen], targets[chosen],
                             probs[chosen].max(axis=1), CLASSES,
                             os.path.join(exp_dir, "misclassified.png"))

    pairs = {}
    for i in wrong:
        pairs[(int(targets[i]), int(preds[i]))] = pairs.get((int(targets[i]), int(preds[i])), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:args.top]
    print("最常见的混淆对（真实 → 预测）：")
    for (t, p), count in top:
        print(f"    {CLASSES[t]:11s} → {CLASSES[p]:11s} {count:4d}")


# --------------------------------------------------------------------------- Grad-CAM
def cmd_gradcam(args) -> None:
    from src.gradcam import GradCAM, overlay_heatmap

    exp_dir = args.exp.rstrip("/\\")
    model, ckpt = load_checkpoint(exp_dir, DEVICE)
    cfg = ckpt["config"]
    size = 224 if cfg["model"].endswith("_pt") else 32
    transform = build_transforms("none", size, train=False)

    from src.data import CIFAR10Local

    dataset = CIFAR10Local(os.path.join(args.data_root, "cifar10.npz"), "test", transform=None)
    data = np.load(os.path.join(exp_dir, "predictions.npz"))
    preds, targets = data["preds"], data["targets"]
    wrong = np.where(preds != targets)[0][: args.num]
    correct = np.where(preds == targets)[0][: args.num]

    # 32×32 输入时 layer4 只有 4×4，上采样后过于块状；用 layer3（8×8）更细腻
    target = model.layer3[-1] if (size == 32 and hasattr(model, "layer3")) else None
    cam = GradCAM(model, target)

    panels = []
    for index in np.concatenate([correct, wrong]):
        image = dataset.images[index]
        tensor = transform(Image.fromarray(image)).unsqueeze(0).to(DEVICE)
        heat = cam(image=tensor, class_index=int(preds[index]))
        panels.append((f"真实{CLASSES_CN[targets[index]]}/预测{CLASSES_CN[preds[index]]}",
                       overlay_heatmap(image, heat)))
    cam.remove()

    import matplotlib.pyplot as plt
    plots.setup_style()
    fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels), 2.4))
    for ax, (label, image) in zip(np.atleast_1d(axes), panels):
        ax.imshow(image)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(exp_dir, "gradcam.png"))
    plt.close(fig)
    print(f"已保存 {os.path.join(exp_dir, 'gradcam.png')}")


def cmd_compare_figures(args) -> None:
    """把各实验的训练曲线拼成一张对比图（损失与准确率）。"""
    import matplotlib.pyplot as plt
    plots.setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for exp in args.exps:
        path = os.path.join(RESULTS, exp, "history.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            history = json.load(f)
        axes[0].plot(history["epoch"], history["val_loss"], label=exp)
        axes[1].plot(history["epoch"], history["val_acc"], label=exp)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("验证损失"); axes[0].set_title("验证损失对比")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("验证准确率"); axes[1].set_title("验证准确率对比")
    axes[0].legend(frameon=False, fontsize=8); axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    fig.savefig(os.path.join(FIGURES, "training_curves_comparison.png"))
    plt.close(fig)


def cmd_ablation(args) -> None:
    """读取消融实验的测试指标，画对比条形图并打印差值。"""
    records, baseline = [], None
    for exp in args.exps:
        path = os.path.join(RESULTS, exp, "test_metrics.json")
        if not os.path.exists(path):
            print(f"跳过 {exp}：缺少结果")
            continue
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        records.append({"name": exp, "test_acc": metrics["overall_accuracy"]})
        if exp == args.baseline:
            baseline = metrics["overall_accuracy"]

    if not records:
        print("没有可用的消融结果")
        return
    os.makedirs(FIGURES, exist_ok=True)
    plots.plot_ablation(records, os.path.join(FIGURES, "ablation.png"),
                        title=args.title, baseline=args.baseline)

    print(f"{'变体':<14}{'测试准确率':>10}{'相对基准':>10}")
    for r in sorted(records, key=lambda x: -x["test_acc"]):
        delta = f"{(r['test_acc'] - baseline) * 100:+.2f} pt" if baseline else "-"
        print(f"{r['name']:<14}{r['test_acc']:>10.2%}{delta:>12}")


# --------------------------------------------------------------------------- 预设队列
PRESETS = {
    # 主力对比：轻量基线 → ResNet18 → SE 版 → 三个预训练模型
    "main": [
        dict(model="simple_cnn", epochs=40, lr=0.05, aug="basic", patience=10),
        dict(model="resnet18", epochs=100, lr=0.1, aug="basic", patience=15),
        dict(model="se_resnet18", epochs=100, lr=0.1, aug="basic", patience=15),
        dict(model="resnet18_pt", epochs=12, lr=3e-4, optimizer="adamw", aug="strong",
             batch_size=96, patience=4, warmup=1),
        dict(model="mobilenetv3_pt", epochs=12, lr=3e-4, optimizer="adamw", aug="strong",
             batch_size=96, patience=4, warmup=1),
        dict(model="vit_b16_pt", epochs=8, lr=1e-4, optimizer="adamw", aug="strong",
             batch_size=32, patience=3, warmup=1, label_smoothing=0.0),
    ],
    # 消融：增强强度、标签平滑、学习率调度
    "ablation": [
        dict(model="resnet18", epochs=40, lr=0.1, aug="none", tag="abl_noaug"),
        dict(model="resnet18", epochs=40, lr=0.1, aug="basic", tag="abl_basic"),
        dict(model="resnet18", epochs=40, lr=0.1, aug="strong", tag="abl_strong"),
        dict(model="resnet18", epochs=40, lr=0.1, aug="basic", label_smoothing=0.0, tag="abl_nols"),
        dict(model="resnet18", epochs=40, lr=0.1, aug="basic", scheduler="step", tag="abl_step"),
    ],
}


def cmd_all(args) -> None:
    presets = PRESETS[args.preset]
    for i, preset in enumerate(presets, 1):
        print(f"\n===== [{i}/{len(presets)}] {preset} =====", flush=True)
        defaults = dict(
            data_root=args.data_root, workers=args.workers, seed=args.seed,
            batch_size=128, optimizer="sgd", lr=0.1, weight_decay=5e-4,
            scheduler="cosine", warmup=5, label_smoothing=0.1, aug="basic",
            mixup=0.0, cutmix=0.0, dropout=0.0, patience=15, tag="", evaluate=False,
            dtype="fp16", channels_last=False, ema=False, ema_decay=0.999,
        )
        defaults.update(preset)   # 预设覆盖默认值
        namespace = argparse.Namespace(**defaults)
        cmd_train(namespace)
        exp = namespace.tag or namespace.model
        cmd_evaluate(argparse.Namespace(exp=os.path.join(RESULTS, exp),
                                        data_root=args.data_root, workers=args.workers))
    cmd_compare(argparse.Namespace(exps=[p.get("tag") or p["model"] for p in presets]))


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CIFAR-10 图像分类实验")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="训练单个模型")
    p.add_argument("--model", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"])
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "step", "none"])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--aug", default="basic", choices=["none", "basic", "strong"])
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--cutmix", type=float, default=0.0)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"],
                   help="混合精度类型；bf16 搭配 channels-last 在本机快约 30%%")
    p.add_argument("--channels-last", action="store_true", help="使用 NHWC 内存格式")
    p.add_argument("--ema", action="store_true", help="启用权重指数滑动平均")
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", default="")
    p.add_argument("--data-root", default="data")
    p.add_argument("--evaluate", action="store_true", help="训练后立即在测试集评估")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="在测试集评估并出图")
    p.add_argument("--exp", required=True)
    p.add_argument("--data-root", default="data")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tta", action="store_true", help="启用水平翻转 TTA")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("compare", help="汇总多个实验的测试准确率")
    p.add_argument("--exps", nargs="+", required=True)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("ablation", help="消融实验对比图")
    p.add_argument("--exps", nargs="+", required=True)
    p.add_argument("--baseline", default="abl_basic")
    p.add_argument("--title", default="消融实验：数据增强、标签平滑与学习率调度")
    p.set_defaults(func=cmd_ablation)

    p = sub.add_parser("curves", help="多个实验的验证曲线对比图")
    p.add_argument("--exps", nargs="+", required=True)
    p.set_defaults(func=cmd_compare_figures)

    p = sub.add_parser("misclassified", help="导出误分类样本与混淆对")
    p.add_argument("--exp", required=True)
    p.add_argument("--num", type=int, default=24)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.set_defaults(func=cmd_misclassified)

    p = sub.add_parser("gradcam", help="Grad-CAM 可视化")
    p.add_argument("--exp", required=True)
    p.add_argument("--num", type=int, default=4)
    p.add_argument("--data-root", default="data")
    p.set_defaults(func=cmd_gradcam)

    p = sub.add_parser("all", help="按预设队列批量训练并评估")
    p.add_argument("--preset", default="main", choices=sorted(PRESETS))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-root", default="data")
    p.set_defaults(func=cmd_all)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "train":
        seed_everything(args.seed)
    args.func(args)
    return 0


if __name__ == "__main__":
    from PIL import Image  # noqa: F401  供 gradcam 子命令使用

    sys.exit(main())
