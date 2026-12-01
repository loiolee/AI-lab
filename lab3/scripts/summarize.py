"""汇总所有实验的结果，生成 Markdown 表格与 CSV。

用法：
    python scripts/summarize.py
    python scripts/summarize.py --exps resnet18 se_resnet18 resnet18_pt
"""

from __future__ import annotations

import argparse
import glob
import json
import os


def collect(results_dir: str, exps: list[str] | None = None) -> list[dict]:
    rows = []
    if exps is None:
        paths = sorted(glob.glob(os.path.join(results_dir, "*", "test_metrics.json")))
    else:
        paths = [os.path.join(results_dir, e, "test_metrics.json") for e in exps]

    for path in paths:
        if not os.path.exists(path):
            continue
        exp = os.path.basename(os.path.dirname(path))
        with open(path, encoding="utf-8") as f:
            metrics = json.load(f)
        history_path = os.path.join(os.path.dirname(path), "history.json")
        history = {}
        if os.path.exists(history_path):
            with open(history_path, encoding="utf-8") as f:
                history = json.load(f)
        rows.append({
            "exp": exp,
            "model": metrics.get("model", exp),
            "params_m": history.get("num_params", 0) / 1e6,
            "best_val": metrics.get("best_val_acc") or history.get("best_val_acc") or 0.0,
            "test_acc": metrics["overall_accuracy"],
            "top5": metrics["top5_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "epochs": history.get("epochs_run", 0),
            "minutes": history.get("train_seconds", 0) / 60,
            "early_stopped": history.get("stopped_early", False),
            "per_class": metrics["per_class_accuracy"],
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    head = ("| 实验 | 参数量(M) | 最佳验证 | 测试准确率 | Top-5 | 宏 F1 | 轮数 | 训练时长 |\n"
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
    body = ""
    for r in sorted(rows, key=lambda x: -x["test_acc"]):
        body += (f"| `{r['exp']}` | {r['params_m']:.2f} | {r['best_val']:.2%} | "
                 f"**{r['test_acc']:.2%}** | {r['top5']:.2%} | {r['macro_f1']:.2%} | "
                 f"{r['epochs']}{'*' if r['early_stopped'] else ''} | {r['minutes']:.1f} min |\n")
    return head + body


def to_class_table(rows: list[dict]) -> str:
    """每类准确率矩阵，便于看哪些类别之间容易混。"""
    if not rows:
        return ""
    classes = list(rows[0]["per_class"].keys())
    head = "| 实验 | " + " | ".join(classes) + " |\n| --- | " + " | ".join(["---:"] * len(classes)) + " |\n"
    body = ""
    for r in sorted(rows, key=lambda x: -x["test_acc"]):
        cells = " | ".join(f"{r['per_class'][c]:.1%}" for c in classes)
        body += f"| `{r['exp']}` | {cells} |\n"
    return head + body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--exps", nargs="*", default=None)
    parser.add_argument("--out", default="results/summary.md")
    args = parser.parse_args()

    rows = collect(args.results, args.exps)
    if not rows:
        print("没有找到任何 test_metrics.json")
        return

    text = "# 实验结果汇总\n\n## 总览\n\n" + to_markdown(rows)
    text += "\n* 轮数后的 `*` 表示触发早停。\n\n## 每类准确率\n\n" + to_class_table(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)

    import csv
    csv_path = os.path.splitext(args.out)[0] + ".csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["exp", "model", "params_m", "best_val", "test_acc", "top5",
                         "macro_f1", "epochs", "minutes", "early_stopped"])
        for r in rows:
            writer.writerow([r["exp"], r["model"], round(r["params_m"], 3),
                             round(r["best_val"], 4), round(r["test_acc"], 4),
                             round(r["top5"], 4), round(r["macro_f1"], 4),
                             r["epochs"], round(r["minutes"], 1), r["early_stopped"]])
    print(f"已写入 {args.out} 与 {csv_path}")


if __name__ == "__main__":
    main()
