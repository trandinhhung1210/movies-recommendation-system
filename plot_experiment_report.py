"""python plot_experiment_report.py experiment_outputs/baseline_....zip"""

import argparse
import csv
import io
import json
import math
from pathlib import Path
from statistics import mean, stdev
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_results(source):
    # Chấp nhận ZIP hoặc thư mục kết quả đã giải nén.
    def read(name):
        if source.is_dir():
            return (source / name).read_text(encoding="utf-8-sig")
        with zipfile.ZipFile(source) as archive:
            return archive.read(name).decode("utf-8-sig")
    status = json.loads(read("status.json"))
    if not status.get("completed") or status.get("smoke_test_only"):
        raise ValueError("Cần kết quả chạy thật đã hoàn tất, không dùng smoke test.")
    rows = list(csv.DictReader(io.StringIO(read("details.csv"))))
    keys = [(r["model"], int(r["k"]), int(r["seed"])) for r in rows]
    expected = {(m, k, s) for m in ("Self MF", "Cornac MF") for k in (10, 20, 50) for s in (1, 42, 3005)}
    if len(keys) != 18 or set(keys) != expected:
        raise ValueError("Cần đủ 18 lượt của hai model, ba cấu hình và ba seed.")
    for row in rows:
        row["k"], row["seed"] = int(row["k"]), int(row["seed"])
        for key in ("recall_at_10", "ndcg_at_10", "train_seconds", "evaluation_seconds"):
            row[key] = float(row[key])
            if not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError("Số liệu không hợp lệ: " + key)
    return rows


def generate(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 220})
    models = ("Self MF", "Cornac MF")
    colors = ("#2166AC", "#D6604D")
    factors = (10, 20, 50)
    x = np.arange(3)

    def save(fig, name):
        fig.savefig(output / (name + ".png"), bbox_inches="tight", facecolor="white")
        fig.savefig(output / (name + ".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def values(model, k, metric):
        return [r[metric] for r in rows if r["model"] == model and r["k"] == k]

    # Error bar là SD qua ba seed, không phải confidence interval.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, metric, title in zip(axes, ("recall_at_10", "ndcg_at_10"), ("Recall@10", "NDCG@10")):
        for model, color, offset in zip(models, colors, (-0.055, 0.055)):
            groups = [values(model, k, metric) for k in factors]
            ax.errorbar(x + offset, [mean(g) for g in groups], yerr=[stdev(g) for g in groups], marker="o", capsize=5, color=color, label=model)
        ax.set(title=title, xlabel="Latent factors", ylabel="Score (mean ± sample SD)", ylim=(0, None))
        ax.set_xticks(x, factors)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    save(fig, "ranking_quality")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, metric, title in zip(axes, ("train_seconds", "evaluation_seconds"), ("Fit time — logarithmic scale", "Evaluation time")):
        for model, color, offset in zip(models, colors, (-0.18, 0.18)):
            groups = [values(model, k, metric) for k in factors]
            averages = [mean(g) for g in groups]
            bars = ax.bar(x + offset, averages, width=0.34, yerr=[stdev(g) for g in groups], capsize=4, color=color, label=model)
            ax.bar_label(bars, labels=[f"{v:.3f}" for v in averages], padding=5, fontsize=9)
        if metric == "train_seconds":
            ax.set_yscale("log")
            ax.set_ylim(0.08, 70)
        else:
            ax.set_ylim(0, 2.4)
        ax.set(title=title, xlabel="Latent factors", ylabel="Seconds (mean ± sample SD)")
        ax.set_xticks(x, factors)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    save(fig, "runtime_comparison")

    # So sánh theo cặp cùng seed để thấy ngoại lệ bị che bởi trung bình.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, metric, title in zip(axes, ("recall_at_10", "ndcg_at_10"), ("Recall@10 difference", "NDCG@10 difference")):
        for seed, color, marker in zip((1, 42, 3005), ("#2166AC", "#D6604D", "#228833"), ("o", "s", "^")):
            differences = []
            for k in factors:
                pair = {r["model"]: r[metric] for r in rows if r["k"] == k and r["seed"] == seed}
                differences.append(pair["Self MF"] - pair["Cornac MF"])
            ax.plot(x, differences, marker=marker, color=color, label=f"Seed {seed}")
        ax.axhline(0, color="#444444", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Latent factors", ylabel="Self MF − Cornac MF")
        ax.set_xticks(x, factors)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    save(fig, "paired_differences")


def main():
    parser = argparse.ArgumentParser(description="Tạo biểu đồ report từ kết quả baseline.")
    parser.add_argument("results", type=Path, help="ZIP hoặc thư mục chứa details.csv và status.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "report" / "experiment_report" / "figures")
    args = parser.parse_args()
    generate(load_results(args.results), args.output)
    print("Đã tạo 3 biểu đồ (PNG và PDF) tại:", args.output.resolve())


if __name__ == "__main__":
    main()
