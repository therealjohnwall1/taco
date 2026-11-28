"""Generate polished report/presentation figures from verified benchmark CSV rows."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "benchmark_results.csv"
FIGURES = ROOT / "report" / "figures"

WORKLOAD_LABELS = {
    "matmul": "MatMul",
    "matmul_bias": "MatMul+Bias",
    "matmul_bias_relu": "MatMul+Bias+ReLU",
    "matmul_bias_gelu": "MatMul+Bias+GELU",
}
VARIANT_LABELS = {
    "torch_unfused": "PyTorch unfused",
    "fused_shape_aware": "Fused shape-aware",
    "fused_fixed_tile": "Fused fixed tile",
}
SHAPE_ORDER = ["square_small", "square_large", "tall", "wide", "skinny_m", "deep_k"]
SHAPE_LABELS = {
    "square_small": "small square",
    "square_large": "large square",
    "tall": "tall",
    "wide": "wide",
    "skinny_m": "skinny-M",
    "deep_k": "deep-K",
}


def load_rows():
    with RESULTS.open() as f:
        return list(csv.DictReader(f))


def geomean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def speedups(rows, workload, variant):
    return [
        float(row["speedup_vs_unfused"])
        for row in rows
        if row["workload"] == workload and row["variant"] == variant
    ]


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.22, linewidth=0.7)
    ax.set_axisbelow(True)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(path)


def plot_geomean(rows):
    workloads = list(WORKLOAD_LABELS)
    variants = ["fused_shape_aware", "fused_fixed_tile"]
    x = np.arange(len(workloads))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#0072B2", "#E69F00"]
    for idx, variant in enumerate(variants):
        vals = [geomean(speedups(rows, w, variant)) for w in workloads]
        bars = ax.bar(x + (idx - 0.5) * width, vals, width, label=VARIANT_LABELS[variant], color=colors[idx])
        ax.bar_label(bars, fmt="%.2f×", padding=2, fontsize=8)
    ax.axhline(1.0, color="#444444", linewidth=1, linestyle="--", alpha=0.8)
    ax.set_xticks(x, [WORKLOAD_LABELS[w] for w in workloads], rotation=12, ha="right")
    ax.set_ylabel("geometric-mean speedup vs. PyTorch unfused")
    ax.set_ylim(0, 2.15)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    save(fig, "speedup_geomean_by_workload.png")


def plot_heatmap(rows):
    workloads = list(WORKLOAD_LABELS)
    data = np.zeros((len(workloads), len(SHAPE_ORDER)))
    for i, workload in enumerate(workloads):
        for j, shape in enumerate(SHAPE_ORDER):
            match = [
                row for row in rows
                if row["workload"] == workload and row["shape_name"] == shape and row["variant"] == "fused_shape_aware"
            ]
            data[i, j] = float(match[0]["speedup_vs_unfused"])
    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    image = ax.imshow(data, cmap="viridis", vmin=0.5, vmax=5.0, aspect="auto")
    ax.set_xticks(np.arange(len(SHAPE_ORDER)), [SHAPE_LABELS[s] for s in SHAPE_ORDER], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(workloads)), [WORKLOAD_LABELS[w] for w in workloads])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = "white" if data[i, j] < 3.3 else "black"
            ax.text(j, i, f"{data[i, j]:.2f}×", ha="center", va="center", fontsize=8, color=color)
    ax.set_title("Shape-aware fused speedup by workload and matrix shape")
    fig.colorbar(image, ax=ax, label="speedup vs. PyTorch unfused")
    fig.tight_layout()
    save(fig, "shape_aware_speedup_heatmap.png")


def plot_launches(rows):
    variants = ["torch_unfused", "fused_fixed_tile", "fused_shape_aware"]
    means = []
    for variant in variants:
        vals = [float(row["kernel_launches"]) for row in rows if row["variant"] == variant]
        means.append(sum(vals) / len(vals))
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    bars = ax.bar([VARIANT_LABELS[v] for v in variants], means, color=["#999999", "#E69F00", "#0072B2"])
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set_ylabel("mean CUDA kernel launches")
    ax.set_ylim(0, 3.2)
    ax.tick_params(axis="x", rotation=12)
    style_axes(ax)
    fig.tight_layout()
    save(fig, "kernel_launch_comparison.png")


def plot_correctness(rows):
    workloads = list(WORKLOAD_LABELS)
    vals = []
    for workload in workloads:
        vals.append(max(float(row["l2_rel_error"]) for row in rows if row["workload"] == workload))
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    bars = ax.bar([WORKLOAD_LABELS[w] for w in workloads], vals, color="#009E73")
    ax.axhline(1e-4, color="#CC0000", linestyle="--", linewidth=1, label="pass threshold")
    ax.set_yscale("log")
    ax.set_ylabel("maximum normalized L2 error")
    ax.tick_params(axis="x", rotation=12)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    save(fig, "correctness_l2_error.png")


def plot_wide_case(rows):
    matches = [
        row for row in rows
        if row["workload"] == "matmul_bias_gelu" and row["shape_name"] == "wide"
    ]
    order = ["torch_unfused", "fused_fixed_tile", "fused_shape_aware"]
    matches.sort(key=lambda row: order.index(row["variant"]))
    vals = [float(row["time_ms"]) for row in matches]
    labels = [VARIANT_LABELS[row["variant"]] for row in matches]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    bars = ax.bar(labels, vals, color=["#999999", "#E69F00", "#0072B2"])
    ax.bar_label(bars, fmt="%.3f ms", padding=2)
    ax.set_ylabel("CUDA event time (ms), lower is better")
    ax.set_title("Wide MatMul+Bias+GELU case study")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.tick_params(axis="x", rotation=12)
    style_axes(ax)
    fig.tight_layout()
    save(fig, "wide_gelu_case_study.png")


def main():
    rows = load_rows()
    plot_geomean(rows)
    plot_heatmap(rows)
    plot_launches(rows)
    plot_correctness(rows)
    plot_wide_case(rows)


if __name__ == "__main__":
    main()
