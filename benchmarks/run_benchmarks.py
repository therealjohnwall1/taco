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
    args = parser.parse_args()

    rows = run_benchmarks(
        output_dir=args.output_dir,
        warmup=args.warmup,
        repeats=args.repeats,
        quick=args.quick,
    )
    print(f"wrote {len(rows)} benchmark rows to {args.output_dir}")


if __name__ == "__main__":
    main()
