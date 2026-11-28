"""Generate polished report/presentation figures from verified benchmark CSV rows."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

CRIMSON = "#B2182B"
DEEP_CRIMSON = "#6E0F1B"
DARK_GRAY = "#4D4D4D"
MID_GRAY = "#8C8C8C"
LIGHT_GRAY = "#D9D9D9"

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


def plot_pipeline():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(9.6, 2.45))
    ax.set_xlim(0, 960)
    ax.set_ylim(0, 240)
    ax.axis("off")

    outer = FancyBboxPatch(
        (190, 24), 550, 192,
        boxstyle="round,pad=0,rounding_size=8",
        facecolor="#FAFAFA", edgecolor="#666666", linewidth=1.2, linestyle=(0, (5, 4)),
    )
    ax.add_patch(outer)
    ax.text(465, 202, "Shape-Aware Fusion Compiler", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#444444")

    def box(x, y, w, h, title, subtitle, face, edge, textcolor="black"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0,rounding_size=6",
            facecolor=face, edgecolor=edge, linewidth=1.5,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.60, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color=textcolor)
        ax.text(x + w / 2, y + h * 0.34, subtitle, ha="center", va="center", fontsize=7.5, color=textcolor)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.4, color="#333333"))

    def elbow(points):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            ax.plot([x1, x2], [y1, y2], color="#333333", linewidth=1.4)
        arrow(*points[-2], *points[-1])

    box(20, 78, 130, 82, "Python DSL", "Lazy tensor API", "#EDEDED", "#777777")
    box(215, 78, 145, 82, "Graph IR (DAG)", "Static shape/type analysis", "#D8D8D8", "#555555")
    box(410, 128, 145, 58, "Operator Fusion", "GEMM + epilogue", "#F3C7CC", CRIMSON)
    box(410, 50, 145, 58, "Shape-Aware Tiler", "Tile size selection", "#E39AA1", DEEP_CRIMSON)
    box(600, 78, 125, 82, "Triton Codegen", "Tiled CUDA kernel", "#BDBDBD", "#444444")
    box(770, 78, 130, 82, "GPU Execution", "Fused kernel", CRIMSON, DEEP_CRIMSON, "white")

    arrow(150, 119, 212, 119)
    elbow([(360, 142), (385, 142), (385, 157), (407, 157)])
    elbow([(360, 96), (385, 96), (385, 79), (407, 79)])
    elbow([(555, 157), (578, 157), (578, 142), (597, 142)])
    elbow([(555, 79), (578, 79), (578, 96), (597, 96)])
    arrow(725, 119, 767, 119)

    fig.tight_layout(pad=0.4)
    save(fig, "compiler_pipeline.png")


def plot_geomean(rows):
    workloads = list(WORKLOAD_LABELS)
    variants = ["fused_shape_aware", "fused_fixed_tile"]
    x = np.arange(len(workloads))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = [CRIMSON, DARK_GRAY]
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
    cmap = LinearSegmentedColormap.from_list(
        "speedup_red", ["#F7F7F7", "#F6C9CD", "#DE6A72", CRIMSON, DEEP_CRIMSON]
    )
    image = ax.imshow(data, cmap=cmap, vmin=0.5, vmax=5.0, aspect="auto")
    ax.set_xticks(np.arange(len(SHAPE_ORDER)), [SHAPE_LABELS[s] for s in SHAPE_ORDER], rotation=20, ha="right")
    ax.set_yticks(np.arange(len(workloads)), [WORKLOAD_LABELS[w] for w in workloads])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = "white" if data[i, j] >= 2.2 else "black"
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
    bars = ax.bar([VARIANT_LABELS[v] for v in variants], means, color=[LIGHT_GRAY, DARK_GRAY, CRIMSON])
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
    bars = ax.bar([WORKLOAD_LABELS[w] for w in workloads], vals, color=DARK_GRAY)
    ax.axhline(1e-4, color=CRIMSON, linestyle="--", linewidth=1, label="pass threshold")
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
    bars = ax.bar(labels, vals, color=[LIGHT_GRAY, DARK_GRAY, CRIMSON])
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
    plot_pipeline()
    plot_geomean(rows)
    plot_heatmap(rows)
    plot_launches(rows)
    plot_correctness(rows)
    plot_wide_case(rows)


if __name__ == "__main__":
    main()
