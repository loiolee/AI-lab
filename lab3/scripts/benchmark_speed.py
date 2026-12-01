"""速度基准：对比 AMP / TF32 / channels_last / batch size 对吞吐的影响。

用法：python scripts/benchmark_speed.py [--model resnet18] [--size 32]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn as nn

# 允许从项目根目录之外直接运行本脚本
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model  # noqa: E402


def bench(model, size, batch, iters, *, amp=True, tf32=False, channels_last=False, dtype=torch.float16):
    device = torch.device("cuda")
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32

    model = model.to(device).train()
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    x = torch.randn(batch, 3, size, size, device=device)
    y = torch.randint(0, 10, (batch,), device=device)
    if channels_last:
        x = x.to(memory_format=torch.channels_last)

    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp, dtype=dtype):
            loss = criterion(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    for _ in range(3):
        step()
    torch.cuda.synchronize()

    start = time.time()
    for _ in range(iters):
        step()
    torch.cuda.synchronize()
    elapsed = time.time() - start

    throughput = batch * iters / elapsed
    del model, optimizer, x, y
    torch.cuda.empty_cache()
    return throughput


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--iters", type=int, default=25)
    args = parser.parse_args()

    configs = [
        ("fp16 bs128", dict(batch=128, amp=True, tf32=False, channels_last=False)),
        ("fp16 bs256", dict(batch=256, amp=True, tf32=False, channels_last=False)),
        ("fp16 bs512", dict(batch=512, amp=True, tf32=False, channels_last=False)),
        ("bf16 bs128", dict(batch=128, amp=True, tf32=False, channels_last=False, dtype=torch.bfloat16)),
        ("bf16 bs256", dict(batch=256, amp=True, tf32=False, channels_last=False, dtype=torch.bfloat16)),
        ("bf16 bs512", dict(batch=512, amp=True, tf32=False, channels_last=False, dtype=torch.bfloat16)),
        ("fp16 bs256 +cl", dict(batch=256, amp=True, tf32=False, channels_last=True)),
        ("bf16 bs256 +cl", dict(batch=256, amp=True, tf32=False, channels_last=True, dtype=torch.bfloat16)),
        ("bf16 bs512 +cl", dict(batch=512, amp=True, tf32=False, channels_last=True, dtype=torch.bfloat16)),
    ]

    print(f"模型 {args.model} 输入 {args.size}×{args.size}")
    base = None
    for name, kwargs in configs:
        batch = kwargs.pop("batch")
        model = build_model(args.model)
        try:
            throughput = bench(model, args.size, batch, args.iters, **kwargs)
        except RuntimeError as error:
            print(f"{name:24s} 失败：{str(error)[:60]}")
            continue
        base = base or throughput
        print(f"{name:24s} {throughput:7.0f} img/s  ×{throughput / base:.2f}  "
              f"-> 45000 张 {45000 / throughput:5.1f}s/epoch")


if __name__ == "__main__":
    main()
