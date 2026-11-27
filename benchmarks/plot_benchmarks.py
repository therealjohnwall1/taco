"""Generate report-ready benchmark charts and a Markdown summary table."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def load_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def _float(row: dict[str, str], key: str) -> float | None:
    try:
        return float(row[key]) if row.get(key) not in (None, "") else None
    except ValueError:
        return None


def write_summary(rows: list[dict[str, str]], output_dir: str | Path) -> Path:
    output = Path(output_dir) / "benchmark_summary.md"
    lines = [
        "# Benchmark summary",
        "",
        "| workload | shape | variant | time (ms) | speedup | TFLOP/s | launches | max error |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        time_ms = _float(row, "time_ms")
        speedup = _float(row, "speedup_vs_unfused")
        tflops = _float(row, "tflops")
        max_error = _float(row, "max_abs_error")
        lines.append(
            "| {workload} | {shape_name} | {variant} | {time} | {speedup_text} | {tflops_text} | {launches} | {error} |".format(
                time=f"{time_ms:.3f}" if time_ms is not None else "-",
                speedup_text=f"{speedup:.2f}x" if speedup is not None else "-",
                tflops_text=f"{tflops:.2f}" if tflops is not None else "-",
                launches=row.get("kernel_launches") or "-",
                error=f"{max_error:.2e}" if max_error is not None else "-",
                **row,
            )
        )
    output.write_text("\n".join(lines) + "\n")
    return output


def write_latex_table(rows: list[dict[str, str]], output_dir: str | Path) -> Path:
    """Export a compact LaTeX-ready benchmark table."""
    output = Path(output_dir) / "benchmark_table.tex"
    lines = [
        "\\begin{tabular}{lllrrr}",
        "\\hline",
        "Workload & Shape & Variant & Time (ms) & Speedup & TFLOP/s \\\\",
        "\\hline",
    ]
    for row in rows:
        time_ms = _float(row, "time_ms")
        speedup = _float(row, "speedup_vs_unfused")
        tflops = _float(row, "tflops")
        if time_ms is None or speedup is None or tflops is None:
            continue
        workload = row["workload"].replace("_", "\\_")
        shape = row["shape_name"].replace("_", "\\_")
        variant = row["variant"].replace("_", "\\_")
        lines.append(
            f"{workload} & {shape} & {variant} & {time_ms:.3f} & {speedup:.2f} & {tflops:.2f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", ""])
    output.write_text("\n".join(lines))
    return output

def plot(rows: list[dict[str, str]], output_dir: str | Path) -> list[Path]:
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["workload"], row["shape_name"])].append(row)

    for (workload, shape), group in grouped.items():
        variants = [row["variant"] for row in group]
        times = [_float(row, "time_ms") or 0.0 for row in group]
        if not any(times):
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(variants, times)
        ax.set_ylabel("time (ms)")
        ax.set_title(f"{workload} on {shape}")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        path = output / f"{workload}_{shape}_time.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)

    by_shape: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["variant"] in {"fused_shape_aware", "fused_fixed_tile"} and _float(row, "tflops"):
            by_shape[row["shape_name"]].append(row)
    if by_shape:
        shapes = sorted(by_shape)
        width = 0.36
        positions = range(len(shapes))
        fixed = []
        aware = []
        for shape in shapes:
            values = {row["variant"]: _float(row, "tflops") or 0.0 for row in by_shape[shape]}
            fixed.append(values.get("fused_fixed_tile", 0.0))
            aware.append(values.get("fused_shape_aware", 0.0))
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.bar([p - width / 2 for p in positions], fixed, width, label="fixed tile")
        ax.bar([p + width / 2 for p in positions], aware, width, label="shape-aware tile")
        ax.set_xticks(list(positions), shapes, rotation=25)
        ax.set_ylabel("TFLOP/s")
        ax.legend()
        fig.tight_layout()
        path = output / "fixed_vs_shape_aware_tflops.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)

    launch_rows = [row for row in rows if _float(row, "kernel_launches") is not None]
    if launch_rows:
        variants = sorted({row["variant"] for row in launch_rows})
        means = []
        for variant in variants:
            values = [_float(row, "kernel_launches") or 0.0 for row in launch_rows if row["variant"] == variant]
            means.append(sum(values) / len(values))
        fig, ax = plt.subplots(figsize=(8, 4.2))
        ax.bar(variants, means)
        ax.set_ylabel("mean CUDA kernel launches")
        ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        path = output / "kernel_launch_count.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot benchmark CSV artifacts.")
    parser.add_argument("--input", default="results/benchmark_results.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    rows = load_rows(args.input)
    summary = write_summary(rows, args.output_dir)
    latex = write_latex_table(rows, args.output_dir)
    try:
        figures = plot(rows, args.output_dir)
    except ImportError:
        figures = []
    print(f"wrote {summary}")
    print(f"wrote {latex}")
    for figure in figures:
        print(f"wrote {figure}")


if __name__ == "__main__":
    main()
