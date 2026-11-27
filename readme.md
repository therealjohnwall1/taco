# Info

CS152 Final project

**Title**: Optimizing Matrix Computations Through GPU Kernel Fusion

## Current pipeline

The repository contains a restricted Python DSL for dense FP32 tensors, a Graph IR with static shape validation, DSL-to-IR lowering, a NumPy reference executor, compiler optimization passes, and a scoped Triton backend for one GEMM followed by a supported elementwise epilogue.

## CPU tests

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The main test suite does not require a GPU.

## GPU execution and benchmarks

Triton requires a Linux environment. On a Windows RTX machine, run the benchmark inside WSL2 Ubuntu with the NVIDIA Windows driver installed; do not use MSYS2 Python or native Windows Python. Python 3.11 or 3.12 is recommended.

Inside WSL2 Ubuntu:

```bash
cd CS152FinalProject
git fetch origin
git checkout main
git pull origin main
python3 --version  # should be 3.11 or 3.12
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-gpu.txt
python -m benchmarks.run_benchmarks --quick --output-dir results
python -m benchmarks.run_benchmarks --output-dir results
```

On Linux, use the same commands from the repository root. The first `pip install` can be large because PyTorch downloads CUDA libraries.

Use `--repeats` and `--warmup` to control measurement length, `--suite` to choose default/transformer/all matrix presets, `--filter-shape` to select a subset, `--exclude-variant` to omit a variant, `--flush-cache` to reduce L2 reuse between iterations, and `--torch-compile` to include the optional `torch.compile` baseline. `--dry-run` validates the complete artifact schema on a CPU-only machine without running CUDA kernels.

The benchmark writes `benchmark_results.csv`, `benchmark_results.json`, and `run_metadata.json` under the output directory. After a GPU run, generate report artifacts with:

```bash
python -m benchmarks.plot_benchmarks --input results/benchmark_results.csv --output-dir results
```

This writes a Markdown summary table and a LaTeX-ready `benchmark_table.tex` and, when matplotlib is installed, timing and fixed-vs-shape-aware TFLOP/s figures. Timed rows include mean kernel-event time, end-to-end wall time, median, p95, interquartile range, throughput, memory bandwidth, launch counts, and normalized L2 correctness error. Metadata captures GPU, CUDA, PyTorch, and Triton versions.

The fused backend currently supports one matrix multiplication followed by a linear chain of bias addition, elementwise addition/multiplication with graph inputs, ReLU, and GELU. Constants, reshapes, multi-output graphs, and chained GEMMs are outside the current fused-kernel scope and should run through the reference executor or future unfused backend.

The public end-to-end API is `compile_and_run(graph, inputs)` in `compiler.py`. It applies the default optimizer, attempts scoped GEMM-epilogue fusion, runs on CUDA when available in `device="auto"` mode, and otherwise falls back to the NumPy reference executor. `compile_module(graph)` exposes the generated Triton source, selected tile configuration, and fusion diagnostics without requiring a GPU.

## Triton/CUDA troubleshooting

- Verify `nvidia-smi` works inside WSL before installing Python dependencies.
- Use Python 3.11 or 3.12 in a virtual environment; MSYS2 and native Windows Python are not supported by this Triton workflow.
- If torch installs without CUDA, reinstall the CUDA-enabled PyTorch wheel appropriate for the driver rather than using the CPU wheel.
- `ModuleNotFoundError: triton` usually means the virtual environment was not activated or `requirements-gpu.txt` was not installed.
- Correctness failures for large K reductions should be compared with normalized L2 error, not exact bitwise equality, because GPU reduction order differs from CPU/PyTorch order.

## Presentation demo walkthrough

```bash
python -m pytest -q
python examples/compile_demo.py --device cpu
python -m benchmarks.run_benchmarks --quick --output-dir demo_results
python -m benchmarks.plot_benchmarks --input demo_results/benchmark_results.csv --output-dir demo_results
```

Useful talking points are the compile trace/tile choice printed by the demo, `demo_results/benchmark_summary.md`, `kernel_launch_count.png`, and `fixed_vs_shape_aware_tflops.png`.
