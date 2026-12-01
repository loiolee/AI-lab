"""训练引擎：单轮训练、验证、早停、学习率调度与完整 fit 流程。

设计要点
    * 混合精度（AMP）在 6GB 显存上把 batch 与速度都提上去，ViT 也能跑；
    * 学习率按 epoch 更新，cosine 带线性 warmup，避免前期大步长破坏 BN 统计量；
    * 早停监控验证集准确率，回滚到最佳权重，避免过拟合后白白训练；
    * 每个 epoch 的 loss/acc/lr/耗时都记入 history，供报告画曲线。
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, AdamW
from torch.optim.lr_scheduler import LambdaLR

from .data import build_loaders
from .losses import MixupCutmix, build_criterion
from .metrics import topk_accuracy
from .models import build_model, count_parameters, get_spec


@dataclass
class TrainConfig:
    """一次训练实验的全部超参数，序列化后即实验记录。"""

    model: str
    epochs: int = 100
    batch_size: int = 128
    optimizer: str = "sgd"          # sgd | adamw
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    scheduler: str = "cosine"       # cosine | step | none
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    aug: str = "basic"              # none | basic | strong
    mixup_alpha: float = 0.0
    cutmix_alpha: float = 0.0
    mix_prob: float = 0.5
    dropout: float = 0.0
    patience: int = 15
    min_delta: float = 1e-4
    clip_grad: float = 0.0
    amp: bool = True
    dtype: str = "fp16"             # fp16 | bf16
    channels_last: bool = False
    ema: bool = False
    ema_decay: float = 0.999
    workers: int = 4
    seed: int = 42
    val_size: int = 5000
    tag: str = ""

    @property
    def name(self) -> str:
        """实验标识，用于结果目录名。"""
        return self.tag or self.model

    @property
    def input_size(self) -> int:
        return get_spec(self.model).input_size

    @property
    def uses_soft_target(self) -> bool:
        return self.mixup_alpha > 0 or self.cutmix_alpha > 0


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class ModelEMA:
    """权重的指数滑动平均（EMA）。

    每个 step 用 ``ema = decay*ema + (1-decay)*param`` 更新影子模型，
    设计意图是滤掉 SGD 后期在最优点附近的抖动。

    **关键：decay 需要 warmup。** 影子模型是从随机初始化拷贝出来的，
    若一开始就用 decay=0.999，每步只吸收 0.1% 的当前权重，训练早期
    （几百步量级）平均结果里仍混有大量初始随机值，验证表现会退化到
    随机水平（实测准确率 10~15%、损失 2.7）。因此按 timm 的做法让
    decay 随步数从 0 逐渐逼近目标值：

        d = decay * (1 - exp(-step / warmup_steps))

    step=1 时 d≈0（几乎直接复制当前权重），step 达到 warmup_steps 的
    数倍后 d→decay，进入正常平滑。本项目 warmup_steps 默认 2000
    （bs128 下约 6 个 epoch）。
    """

    def __init__(self, model: nn.Module, decay: float = 0.999,
                 warmup_steps: int = 2000):
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self.decay = decay
        self.warmup_steps = max(1, warmup_steps)
        self.step = 0

    def _current_decay(self) -> float:
        if self.step >= self.warmup_steps * 5:
            return self.decay
        return self.decay * (1.0 - math.exp(-self.step / self.warmup_steps))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = self._current_decay()
        for ema_param, param in zip(self.module.parameters(), model.parameters()):
            ema_param.mul_(d).add_(param.detach(), alpha=1.0 - d)
        # BN 的 running stats 直接跟随当前模型：影子模型从不做前向，
        # 若对 buffer 也做平均会冻结在初始值（mean=0, var=1）。
        for ema_buffer, buffer in zip(self.module.buffers(), model.buffers()):
            ema_buffer.copy_(buffer)


def _lr_lambda(cfg: TrainConfig):
    """warmup 线性升温 + 主阶段 cosine/step/常数。"""
    def schedule(epoch: int) -> float:
        if cfg.warmup_epochs > 0 and epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        progress = (epoch - cfg.warmup_epochs) / max(1, cfg.epochs - cfg.warmup_epochs)
        progress = min(progress, 1.0)
        if cfg.scheduler == "cosine":
            return 0.01 + 0.99 * 0.5 * (1.0 + np.cos(np.pi * progress))
        if cfg.scheduler == "step":
            return 0.1 ** int(progress >= 0.5) * 0.1 ** int(progress >= 0.75)
        return 1.0
    return schedule


def build_optimizer(model: nn.Module, cfg: TrainConfig):
    if cfg.optimizer == "sgd":
        return SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                   weight_decay=cfg.weight_decay, nesterov=True)
    if cfg.optimizer == "adamw":
        return AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"未知优化器 {cfg.optimizer!r}")


def _maybe_upsample(images: torch.Tensor, resize_to: int) -> torch.Tensor:
    """在 GPU 上把 32×32 上采样到网络需要的边长。

    预训练模型要求 224 输入，但 CPU 侧双三次插值是数据管线的瓶颈
    （实测单轮 137s 中有 130s 花在这里）。归一化与插值都是线性操作、可交换，
    因此把 Resize 移到归一化之后、GPU 上执行，结果等价而速度快两个数量级。
    """
    if resize_to and images.shape[-1] != resize_to:
        return F.interpolate(images, size=(resize_to, resize_to),
                             mode="bicubic", align_corners=False, antialias=True)
    return images


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    scaler,
    mixer: MixupCutmix | None,
    clip_grad: float = 0.0,
    resize_to: int = 0,
    amp_dtype: torch.dtype = torch.float16,
    channels_last: bool = False,
    ema: "ModelEMA | None" = None,
) -> tuple[float, float]:
    """返回 (平均损失, 训练准确率)。"""
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    for images, targets in loader:
        images = _maybe_upsample(images.to(device, non_blocking=True), resize_to)
        if channels_last:
            images = images.to(memory_format=torch.channels_last)
        targets = targets.to(device, non_blocking=True)

        if mixer is not None:
            images, soft_targets = mixer(images, targets)
        else:
            soft_targets = None

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None or amp_dtype == torch.bfloat16,
                                dtype=amp_dtype):
            logits = model(images)
            if soft_targets is not None:
                loss = criterion(logits, soft_targets)
            else:
                loss = criterion(logits, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            if clip_grad > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        total_loss += loss.item() * targets.size(0)
        total_correct += (logits.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model: nn.Module, loader, criterion, device: torch.device,
             resize_to: int = 0) -> dict:
    """在给定 loader 上评估，返回损失、准确率、Top-5 与全部预测。"""
    model.eval()
    total_loss, total, top1, top5 = 0.0, 0, 0, 0.0
    all_logits, all_targets = [], []
    for images, targets in loader:
        images = _maybe_upsample(images.to(device, non_blocking=True), resize_to)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        top1 += (logits.argmax(1) == targets).sum().item()
        top5 += topk_accuracy(logits.float(), targets, k=5) * targets.size(0)
        all_logits.append(logits.float().cpu())
        all_targets.append(targets.cpu())
    return {
        "loss": total_loss / total,
        "acc": top1 / total,
        "top5": top5 / total,
        "logits": torch.cat(all_logits),
        "targets": torch.cat(all_targets),
    }


def fit(cfg: TrainConfig, data_root: str = "data", out_dir: str = "results") -> dict:
    """完整训练流程：训练 → 每轮验证 → 早停 → 载入最佳权重。"""
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = os.path.join(out_dir, cfg.name)
    os.makedirs(exp_dir, exist_ok=True)

    train_loader, val_loader, _ = build_loaders(
        data_root=data_root,
        batch_size=cfg.batch_size,
        val_size=cfg.val_size,
        aug=cfg.aug,
        size=cfg.input_size,
        workers=cfg.workers,
        seed=cfg.seed,
        defer_resize=cfg.input_size != 32,   # 上采样交给 GPU
    )

    model = build_model(cfg.model, num_classes=10, dropout=cfg.dropout).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    n_params = count_parameters(model)

    criterion = build_criterion(cfg.label_smoothing, use_soft=cfg.uses_soft_target)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg)
    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda(cfg))

    amp_dtype = torch.bfloat16 if cfg.dtype == "bf16" else torch.float16
    # bf16 的动态范围与 fp32 相同，不需要 GradScaler；fp16 必须配
    use_scaler = cfg.amp and device.type == "cuda" and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    mixer = MixupCutmix(cfg.mixup_alpha, cfg.cutmix_alpha, cfg.mix_prob, 10, cfg.seed) if cfg.uses_soft_target else None
    # EMA 的 decay warmup 按总步数的 10% 自适应：短训练用短窗口，
    # 否则 decay 还没爬到目标值训练就结束了，平均效果被稀释。
    total_steps = max(1, len(train_loader) * cfg.epochs)
    ema_warmup = int(min(2000, max(200, total_steps // 10)))
    ema = ModelEMA(model, cfg.ema_decay, ema_warmup) if cfg.ema else None

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
               "lr": [], "epoch_time": [], "config": asdict(cfg), "num_params": n_params}
    best_acc, best_epoch, best_state, stale = 0.0, -1, None, 0
    started = time.time()

    for epoch in range(cfg.epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler, mixer,
            cfg.clip_grad, resize_to=cfg.input_size, amp_dtype=amp_dtype,
            channels_last=cfg.channels_last, ema=ema)
        # 启用 EMA 时用影子模型做验证，它才是最终要部署的权重
        eval_model = ema.module if ema is not None else model
        val = evaluate(eval_model, val_loader, eval_criterion, device, resize_to=cfg.input_size)
        scheduler.step()

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        history["epoch_time"].append(time.time() - t0)

        improved = val["acc"] > best_acc + cfg.min_delta
        if improved:
            best_acc, best_epoch, stale = val["acc"], epoch + 1, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in (eval_model.state_dict()).items()}
        else:
            stale += 1

        print(f"[{cfg.name}] epoch {epoch + 1:3d}/{cfg.epochs} | "
              f"train {train_loss:.4f}/{train_acc:.4f} | val {val['loss']:.4f}/{val['acc']:.4f} | "
              f"lr {history['lr'][-1]:.2e} | {history['epoch_time'][-1]:.1f}s"
              + (" *" if improved else ""), flush=True)

        if stale >= cfg.patience:
            print(f"[{cfg.name}] 早停：验证准确率 {cfg.patience} 轮未提升", flush=True)
            break

    elapsed = time.time() - started
    if best_state is not None:
        model.load_state_dict(best_state)

    torch.save({"model": cfg.model, "state_dict": model.state_dict(), "config": asdict(cfg)},
               os.path.join(exp_dir, "best.pt"))
    history.update({
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "train_seconds": elapsed,
        "stopped_early": len(history["epoch"]) < cfg.epochs,
    })
    with open(os.path.join(exp_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    print(f"[{cfg.name}] 完成：最佳验证准确率 {best_acc:.4f} @ epoch {best_epoch}，"
          f"用时 {elapsed / 60:.1f} 分钟", flush=True)
    return history


def load_checkpoint(exp_dir: str, device: torch.device) -> tuple[nn.Module, dict]:
    """从实验目录恢复模型与配置。"""
    ckpt = torch.load(os.path.join(exp_dir, "best.pt"), map_location="cpu", weights_only=False)
    cfg_dict = ckpt["config"]
    model = build_model(ckpt["model"], num_classes=10, dropout=cfg_dict.get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def evaluate_tta(model: nn.Module, loader, criterion, device: torch.device,
                 resize_to: int = 0) -> dict:
    """测试时增强（TTA）：原图与水平翻转的 logits 取平均。

    水平翻转是 CIFAR-10 中语义不变的变换，两次前向平均可以压低单次预测的方差，
    通常带来 0.2~0.6 个百分点提升，且不需要重训。
    """
    model.eval()
    total_loss, total, top1, top5 = 0.0, 0, 0, 0.0
    all_logits, all_targets = [], []
    for images, targets in loader:
        images = _maybe_upsample(images.to(device, non_blocking=True), resize_to)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(images)
            logits_flip = model(torch.flip(images, dims=[3]))
            loss = criterion((logits + logits_flip) / 2, targets)
        logits = (logits.float() + logits_flip.float()) / 2
        total_loss += loss.item() * targets.size(0)
        total += targets.size(0)
        top1 += (logits.argmax(1) == targets).sum().item()
        top5 += topk_accuracy(logits, targets, k=5) * targets.size(0)
        all_logits.append(logits.cpu())
        all_targets.append(targets.cpu())
    return {
        "loss": total_loss / total,
        "acc": top1 / total,
        "top5": top5 / total,
        "logits": torch.cat(all_logits),
        "targets": torch.cat(all_targets),
    }
