#!/usr/bin/env bash
# Live class demo: paged walkthrough of the kernel-fusion compiler on this laptop's GPU.
# Usage: ./demo.sh            (press Enter to advance each step)
#        ./demo.sh --no-pause (unattended; use once before class to warm the Triton cache)
set -euo pipefail
cd "$(dirname "$0")"
PY=.env/bin/python
export TRITON_DEFAULT_FP_FUSION=1  # keep current default, silence the 3.9 deprecation warning

PAUSE=1
[[ "${1:-}" == "--no-pause" ]] && PAUSE=0

step() {
    printf '\n\033[1;36m===== STEP %s: %s =====\033[0m\n' "$1" "$2"
    printf '\033[1m$ %s\033[0m\n' "$3"
    if [[ $PAUSE == 1 ]]; then
        read -rp ">>> Press Enter to run (Ctrl-C to abort) "
    fi
}

step 1/5 "Environment: GPU + CUDA check" \
    "nvidia-smi + torch.cuda.is_available()"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch, triton; print('torch', torch.__version__, '| triton', triton.__version__, '| cuda available:', torch.cuda.is_available())"

step 2/5 "Correctness: full CPU test suite" \
    "$PY -m pytest -q"
$PY -m pytest -q

step 3/5 "Compile one GEMM+bias+ReLU graph to a single fused Triton kernel" \
    "$PY examples/compile_demo.py --device cuda --verbose"
$PY examples/compile_demo.py --device cuda --verbose

step 4/5 "Benchmark: fused vs torch unfused, 3 shapes x 4 workloads" \
    "$PY -m benchmarks.run_benchmarks --quick --output-dir demo_results"
$PY -m benchmarks.run_benchmarks --quick --output-dir demo_results

step 5/5 "Results: summary table + plots" \
    "$PY -m benchmarks.plot_benchmarks --input demo_results/benchmark_results.csv --output-dir demo_results"
$PY -m benchmarks.plot_benchmarks --input demo_results/benchmark_results.csv --output-dir demo_results
cat demo_results/benchmark_summary.md
for png in demo_results/kernel_launch_count.png demo_results/fixed_vs_shape_aware_tflops.png; do
    if command -v xdg-open >/dev/null && [[ $PAUSE == 1 ]]; then xdg-open "$png" >/dev/null 2>&1 || true; fi
done

printf '\n\033[1;32mDemo complete. Figures and CSV are in demo_results/ (fallback: committed results/).\033[0m\n'