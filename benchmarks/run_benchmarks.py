"""Command-line entry point for the GPU benchmark sweep."""

from __future__ import annotations

import argparse

from benchmarks.benchmark import run_benchmarks


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fused vs unfused GEMM epilogues.")
    parser.add_argument("--output-dir", default="results", help="directory for CSV/JSON artifacts")
    parser.add_argument("--warmup", type=int, default=10, help="warmup iterations per variant")
    parser.add_argument("--repeats", type=int, default=50, help="timed iterations per variant")
    parser.add_argument("--quick", action="store_true", help="run the smaller shape subset")
    parser.add_argument("--suite", default="default", choices=("default", "quick", "transformer", "all"), help="matrix shape suite")
    parser.add_argument("--filter-shape", help="run only shape names containing this substring")
    parser.add_argument("--exclude-variant", action="append", default=[], help="omit a benchmark variant; repeatable")
    parser.add_argument("--torch-compile", action="store_true", help="include a torch.compile baseline")
    parser.add_argument("--flush-cache", action="store_true", help="flush a 32MiB buffer between timed iterations")
    parser.add_argument("--dry-run", action="store_true", help="validate schema and artifact export without CUDA")
    args = parser.parse_args()

    rows = run_benchmarks(
        output_dir=args.output_dir,
        warmup=args.warmup,
        repeats=args.repeats,
        quick=args.quick,
        include_torch_compile=args.torch_compile,
        shape_filter=args.filter_shape,
        dry_run=args.dry_run,
        exclude_variants=tuple(args.exclude_variant),
        suite=args.suite,
        flush_cache=args.flush_cache,
    )
    print(f"wrote {len(rows)} benchmark rows to {args.output_dir}")


if __name__ == "__main__":
    main()
