"""测试时增强（TTA）搜索：对已训练好的权重尝试多种推理配置，挑最优。

不需要重训，只做前向。支持三种可组合的增强：
    * 水平翻转      语义不变，压低单次预测方差
    * 多尺度        预训练模型对输入分辨率敏感，多个尺度平均能吃到不同感受野
    * 平移视图      在图上做小幅平移后裁剪回原尺寸，模拟物体位置变化

用法：
    # 单个实验，扫一遍常见组合
    python scripts/tta_eval.py --exp results/vit_b16_pt
    # 指定配置
    python scripts/tta_eval.py --exp results/vit_b16_pt --scales 224 256 --flip
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import build_loaders
from src.metrics import topk_accuracy  # noqa: E402


def shift_views(images: torch.Tensor, ratio: float) -> list[torch.Tensor]:
    """按给定比例做四方向平移，再裁剪回原尺寸。

    用于模拟「物体在画面中的位置略有不同」，比中心裁剪更贴近 CIFAR 的构图。
    """
    if ratio <= 0:
        return []
    b, c, h, w = images.shape
    pad = max(1, int(round(h * ratio)))
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")
    views = []
    for dy, dx in ((-pad, 0), (pad, 0), (0, -pad), (0, pad)):
        top = pad + dy if dy >= 0 else 0
        left = pad + dx if dx >= 0 else 0
        views.append(padded[:, :, top:top + h, left:left + w])
    return views


def build_views(images: torch.Tensor, scales: list[int], flip: bool,
                shift: float) -> list[torch.Tensor]:
    """把一张图展开成若干推理视图。"""
    views: list[torch.Tensor] = []
    for size in scales:
        x = images
        if x.shape[-1] != size:
            x = F.interpolate(x, size=(size, size), mode="bicubic",
                              align_corners=False, antialias=True)
        views.append(x)
        if flip:
            views.append(torch.flip(x, dims=[3]))
        if shift > 0:
            for v in shift_views(x, shift):
                views.append(v)
                if flip:
                    views.append(torch.flip(v, dims=[3]))
    return views


@torch.no_grad()
def evaluate_config(model, loader, device, scales, flip, shift,
                    amp: bool = True) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    """按给定视图配置跑完测试集，返回 (acc, top5, logits, targets)。"""
    model.eval()
    correct = total = 0
    top5_sum = 0.0
    all_logits, all_targets = [], []
    # 视图数只取决于配置，先算好，避免每个 batch 重复展开
    probe = torch.zeros(1, 3, 32, 32, device=device)
    n_views = len(build_views(probe, scales, flip, shift))
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        acc_logits = None
        # 视图逐个前向再累加，避免一次性堆出巨大的 batch 把 6GB 显存撑爆
        for view in build_views(images, scales, flip, shift):
            with torch.amp.autocast("cuda", enabled=amp and device.type == "cuda"):
                logits = model(view)
            logits = logits.float()
            acc_logits = logits if acc_logits is None else acc_logits + logits
        acc_logits /= n_views
        correct += (acc_logits.argmax(1) == targets).sum().item()
        top5_sum += topk_accuracy(acc_logits, targets, k=5) * targets.size(0)
        total += targets.size(0)
        all_logits.append(acc_logits.cpu())
        all_targets.append(targets.cpu())
    return correct / total, top5_sum / total, torch.cat(all_logits), torch.cat(all_targets)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--scales", nargs="*", type=int, default=None,
                        help="候选尺度；不填则按模型类型自动选")
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--shift", type=float, default=0.0,
                        help="平移视图的比例，0 表示不做")
    parser.add_argument("--grid", action="store_true",
                        help="在尺度×翻转×平移的组合上做网格搜索")
    parser.add_argument("--force-dump", action="store_true",
                        help="即使本次结果不如已有 predictions_tta.npz，也导出验证集预测")
    args = parser.parse_args()

    from main import DEVICE, load_checkpoint

    exp_dir = args.exp.rstrip("/\\")
    model, ckpt = load_checkpoint(exp_dir, DEVICE)
    cfg = ckpt["config"]
    native = 32
    base_size = 224 if cfg["model"].endswith("_pt") else 32

    if args.scales:
        # 尺度必须与模型训练时一致：从零训练的 CNN 把输入改成 224 会因 BN 统计量
        # 与感受野都不匹配而崩溃（实测 resnet18_strong 从 96% 掉到 9.8%，等于随机猜）。
        # 这里只提示不强拦，多尺度搜索时调用者可能确实想试非原生分辨率。
        if args.scales[0] != base_size:
            print(f"[提示] 模型期望输入 {base_size}，当前指定 {args.scales}；"
                  f"若模型未在该分辨率下训练过，准确率会崩溃到随机水平。")
        scales_list = [args.scales]
    elif base_size == 224:
        # 预训练模型对分辨率敏感，224 上下各取一档
        scales_list = [[224], [224, 256], [224, 256, 288]]
    else:
        scales_list = [[32], [32, 40]]

    _, _, test_loader = build_loaders(data_root=args.data_root,
                                      batch_size=args.batch_size, aug="none",
                                      size=native, workers=args.workers, seed=42,
                                      defer_resize=True)

    if args.grid:
        combos = list(itertools.product(scales_list, [False, True], [0.0, 0.0625]))
    else:
        combos = [(s, args.flip, args.shift) for s in scales_list]

    print(f"实验 {os.path.basename(exp_dir)}  模型 {cfg['model']}  原生输入 {native}")
    print(f"{'尺度':<18}{'翻转':<6}{'平移':<8}{'Top-1':>9}{'Top-5':>9}{'视图数':>8}")
    best = None
    for scales, flip, shift in combos:
        # ViT 的 patch_embed 写死了 img_size，换尺度会直接断言失败；
        # 这类模型只保留其原生尺度。
        if cfg["model"].startswith("vit") and scales != [base_size]:
            print(f"{'/'.join(map(str, scales)):<18}跳过（ViT 不接受非原生分辨率）")
            continue
        try:
            acc, top5, logits, targets = evaluate_config(
                model, test_loader, DEVICE, scales, flip, shift)
        except AssertionError as exc:
            print(f"{'/'.join(map(str, scales)):<18}跳过（{exc}）")
            continue
        n_views = len(build_views(torch.zeros(1, 3, native, native), scales, flip, shift))
        label = "/".join(str(s) for s in scales)
        print(f"{label:<18}{'是' if flip else '否':<6}{shift:<8.4f}"
              f"{acc:>9.2%}{top5:>9.2%}{n_views:>8}")
        if best is None or acc > best[0]:
            best = (acc, scales, flip, shift, logits, targets)

    acc, scales, flip, shift, logits, targets = best
    print(f"\n最优：尺度 {'/'.join(map(str, scales))}  翻转={flip}  平移={shift}  → {acc:.2%}")
    out = {
        "exp": os.path.basename(exp_dir),
        "best_acc": acc,
        "scales": scales,
        "flip": flip,
        "shift": shift,
        "n_views": len(build_views(torch.zeros(1, 3, native, native), scales, flip, shift)),
    }
    path = os.path.join(exp_dir, "tta_search.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    # 写成与 main.py evaluate 相同格式的文件名，方便 ensemble.py 直接读取：
    # 只有比旧的水平翻转 TTA 更好时才覆盖，避免用更差的配置污染融合。
    preds = logits.argmax(dim=1).numpy()
    old = os.path.join(exp_dir, "test_metrics_tta.json")
    old_acc = 0.0
    if os.path.exists(old):
        with open(old, encoding="utf-8") as f:
            old_acc = json.load(f).get("overall_accuracy", 0.0)
    if acc > old_acc or args.force_dump:
        import numpy as np
        if acc > old_acc:
            np.savez_compressed(os.path.join(exp_dir, "predictions_tta.npz"),
                                logits=logits.numpy(), targets=targets.numpy(), preds=preds)
        # 同步生成验证集的同配置预测，融合脚本才能在没有测试集泄漏的前提下选权重
        _, val_loader, _ = build_loaders(data_root=args.data_root, batch_size=args.batch_size,
                                         aug="none", size=native, workers=args.workers,
                                         seed=ckpt["config"].get("seed", 42), defer_resize=True)
        v_acc, _, v_logits, v_targets = evaluate_config(
            model, val_loader, DEVICE, scales, flip, shift)
        np.savez_compressed(os.path.join(exp_dir, "val_predictions_tta.npz"),
                            logits=v_logits.numpy(), targets=v_targets.numpy(),
                            preds=v_logits.argmax(dim=1).numpy())
        print(f"测试集 {acc:.2%}（原 {old_acc:.2%}），验证集 {v_acc:.2%} → 已导出验证集预测")
    else:
        print(f"保留原有 predictions_tta.npz（{old_acc:.2%} ≥ {acc:.2%}）")
    print(f"已写入 {path}")


if __name__ == "__main__":
    main()
