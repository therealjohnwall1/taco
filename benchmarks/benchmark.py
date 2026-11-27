"""GPU benchmark harness for fused and unfused GEMM epilogue execution.

This module intentionally keeps CUDA-only imports inside functions so the CPU
test suite can validate benchmark construction without torch, Triton, or a GPU.
"""

from __future__ import annotations

import csv
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from IR_Definition.ir import Graph
from IR_Definition.ir import OpType
from KernelGenerate.fusion import match_gemm_epilogue
from KernelGenerate.runtime import FusedGemmKernel, _import_gpu_runtime
from KernelGenerate.tiling import TileConfig, choose_tile_config, fixed_tile_config


@dataclass(frozen=True)
class Workload:
    name: str
    use_bias: bool
    activation: str | None


WORKLOADS = (
    Workload("matmul", False, None),
    Workload("matmul_bias", True, None),
    Workload("matmul_bias_relu", True, "relu"),
    Workload("matmul_bias_gelu", True, "gelu"),
)

DEFAULT_SHAPES = (
    ("square_small", (128, 128, 128)),
    ("square_large", (1024, 1024, 1024)),
    ("tall", (2048, 128, 256)),
    ("wide", (128, 2048, 256)),
    ("skinny_m", (16, 1024, 512)),
    ("deep_k", (256, 256, 4096)),
)

QUICK_SHAPES = DEFAULT_SHAPES[:3]

TRANSFORMER_SHAPES = (
    ("bert_base_ffn_expand", (512, 3072, 768)),
    ("bert_base_ffn_project", (512, 768, 3072)),
    ("llama_like_ffn_expand", (512, 4096, 1024)),
    ("llama_like_ffn_project", (512, 1024, 4096)),
    ("skinny_decode", (16, 4096, 1024)),
)

SUITES = {
    "default": DEFAULT_SHAPES,
    "quick": QUICK_SHAPES,
    "transformer": TRANSFORMER_SHAPES,
    "all": DEFAULT_SHAPES + TRANSFORMER_SHAPES,
}


def build_workload_graph(workload: Workload, m: int, n: int, k: int) -> Graph:
    graph = Graph()
    a = graph.input("A", (m, k))
    b = graph.input("B", (k, n))
    out = graph.matmul(a, b)
    if workload.use_bias:
        out = graph.bias_add(out, graph.input("bias", (n,)))
    if workload.activation == "relu":
        out = graph.relu(out)
    elif workload.activation == "gelu":
        out = graph.gelu(out)
    elif workload.activation is not None:
        raise ValueError(f"Unsupported activation {workload.activation!r}.")
    graph.set_outputs([out])
    return graph


def _torch_epilogue(plan, value, inputs, torch):
    for epilogue in plan.epilogues:
        op_type = epilogue.node.op_type
        if op_type == OpType.BIAS_ADD:
            value = value + inputs[epilogue.external.name]
        elif op_type == OpType.ADD:
            value = value + inputs[epilogue.external.name]
        elif op_type == OpType.MULTIPLY:
            value = value * inputs[epilogue.external.name]
        elif op_type == OpType.RELU:
            value = torch.relu(value)
        elif op_type == OpType.GELU:
            value = torch.nn.functional.gelu(value, approximate="tanh")
        else:
            raise ValueError(f"Unsupported benchmark epilogue {op_type}.")
    return value


def make_torch_inputs(plan, torch, device="cuda", seed: int = 0) -> dict[str, object]:
    torch.manual_seed(seed)
    return {
        tensor.name: torch.randn(tuple(tensor.shape), device=device, dtype=torch.float32).contiguous()
        for tensor in plan.graph.inputs
    }


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((percentile / 100) * (len(ordered) - 1))))
    return ordered[index]


def _time_cuda_samples(fn: Callable[[], object], torch, warmup: int, repeats: int, flush_cache: bool = False) -> list[float]:
    flush_buffer = torch.empty(8 * 1024 * 1024, device="cuda", dtype=torch.float32) if flush_cache else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        if flush_buffer is not None:
            flush_buffer.zero_()
            torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def _time_wall_samples(fn: Callable[[], object], torch, repeats: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1e3)
    return samples


def _time_cuda(fn: Callable[[], object], torch, warmup: int, repeats: int) -> float:
    samples = _time_cuda_samples(fn, torch, warmup, repeats, flush_cache)
    return sum(samples) / len(samples)


def _performance_metrics(m: int, n: int, k: int, time_ms: float | None) -> dict[str, float | None]:
    if not time_ms:
        return {"tflops": None, "memory_gb_s": None}
    seconds = time_ms / 1e3
    flops = 2.0 * m * n * k
    # FP32 reads for A/B plus one output write. Epilogue traffic is small for
    # bias-only workloads and intentionally not counted exactly here.
    bytes_moved = 4.0 * ((m * k) + (k * n) + (m * n))
    return {
        "tflops": flops / seconds / 1e12,
        "memory_gb_s": bytes_moved / seconds / 1e9,
    }


def _count_kernel_launches(fn: Callable[[], object], torch) -> int | None:
    """Best-effort CUDA kernel count across torch profiler versions."""
    try:
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as prof:
            fn()
            torch.cuda.synchronize()
        count = 0
        for event in prof.events():
            device_type = getattr(event, "device_type", None)
            if str(device_type).endswith("CUDA") and "kernel" in event.name.lower():
                count += 1
        if count == 0:
            rows = prof.key_averages()
            return sum(row.count for row in rows if getattr(row, "device_time_total", 0) > 0) or None
        return count
    except Exception:
        return None


def _error_metrics(got, expected, torch) -> tuple[float, float, float, float, bool]:
    error = torch.abs(got - expected)
    scale = torch.maximum(torch.abs(expected), torch.ones_like(expected))
    rel_error = error / scale
    error_norm = torch.linalg.vector_norm(got - expected)
    expected_norm = torch.linalg.vector_norm(expected)
    l2_rel_error = float((error_norm / expected_norm.clamp_min(1e-12)).detach().cpu().item())
    return (
        float(torch.max(error).detach().cpu().item()),
        float(torch.mean(error).detach().cpu().item()),
        float(torch.max(rel_error).detach().cpu().item()),
        l2_rel_error,
        bool(l2_rel_error <= 1e-4),
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def benchmark_one(
    workload: Workload,
    shape_name: str,
    shape: tuple[int, int, int],
    warmup: int,
    repeats: int,
    include_torch_compile: bool = False,
    exclude_variants: tuple[str, ...] = (),
    flush_cache: bool = False,
) -> list[dict[str, object]]:
    torch, _triton = _import_gpu_runtime()
    m, n, k = shape
    graph = build_workload_graph(workload, m, n, k)
    plan = match_gemm_epilogue(graph)
    seed = sum(ord(c) for c in f"{workload.name}:{shape_name}")
    inputs = make_torch_inputs(plan, torch, seed=seed)

    def unfused():
        value = inputs[plan.lhs.name] @ inputs[plan.rhs.name]
        return _torch_epilogue(plan, value, inputs, torch)

    variants: list[tuple[str, Callable[[], object], TileConfig | None]] = [
        ("torch_unfused", unfused, None),
    ]
    if include_torch_compile and hasattr(torch, "compile"):
        variants.append(("torch_compile_unfused", torch.compile(unfused), None))

    shape_config = choose_tile_config(m, n, k)
    fixed_config = fixed_tile_config()
    shape_kernel = FusedGemmKernel(graph, shape_config)
    fixed_kernel = FusedGemmKernel(graph, fixed_config)
    variants.extend(
        [
            ("fused_shape_aware", lambda: shape_kernel.run_torch(inputs), shape_config),
            ("fused_fixed_tile", lambda: fixed_kernel.run_torch(inputs), fixed_config),
        ]
    )
    variants = [item for item in variants if item[0] not in exclude_variants]

    expected = unfused()
    torch.cuda.synchronize()
    rows: list[dict[str, object]] = []
    unfused_ms: float | None = None

    for variant_name, fn, config in variants:
        row = {
            "workload": workload.name,
            "shape_name": shape_name,
            "m": m,
            "n": n,
            "k": k,
            "variant": variant_name,
            "time_ms": None,
            "wall_time_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "iqr_ms": None,
            "tflops": None,
            "memory_gb_s": None,
            "speedup_vs_unfused": None,
            "kernel_launches": None,
            "max_abs_error": None,
            "mean_abs_error": None,
            "max_rel_error": None,
            "l2_rel_error": None,
            "correctness_passed": None,
            "error_message": None,
        }
        if config is not None:
            row.update(asdict(config))
        try:
            got = fn()
            torch.cuda.synchronize()
            max_error, mean_error, max_rel_error, l2_rel_error, passed = _error_metrics(got, expected, torch)
            row["max_abs_error"] = max_error
            row["mean_abs_error"] = mean_error
            row["max_rel_error"] = max_rel_error
            row["l2_rel_error"] = l2_rel_error
            row["correctness_passed"] = passed
            samples = _time_cuda_samples(fn, torch, warmup, repeats, flush_cache)
            elapsed = sum(samples) / len(samples)
            row["time_ms"] = elapsed
            wall_samples = _time_wall_samples(fn, torch, repeats)
            row["wall_time_ms"] = sum(wall_samples) / len(wall_samples)
            row["median_ms"] = _percentile(samples, 50)
            row["p95_ms"] = _percentile(samples, 95)
            row["iqr_ms"] = _percentile(samples, 75) - _percentile(samples, 25)
            row.update(_performance_metrics(m, n, k, elapsed))
            row["kernel_launches"] = _count_kernel_launches(fn, torch)
            if variant_name == "torch_unfused":
                unfused_ms = elapsed
        except Exception as exc:
            row["error_message"] = f"{type(exc).__name__}: {exc}"[:500]
        rows.append(row)

    for row in rows:
        if unfused_ms and row["time_ms"]:
            row["speedup_vs_unfused"] = unfused_ms / float(row["time_ms"])
    return rows


def write_results(rows: Iterable[dict[str, object]], output_dir: str | Path) -> tuple[Path, Path]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    csv_path = output / "benchmark_results.csv"
    json_path = output / "benchmark_results.json"

    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")

    torch_meta: dict[str, object] = {}
    try:
        torch, triton = _import_gpu_runtime()
        torch_meta = {
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
        }
    except Exception:
        pass
    metadata = {
        "created_unix": time.time(),
        "git_commit": _git_commit(),
        **torch_meta,
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return csv_path, json_path


def _selected_shapes(quick: bool, shape_filter: str | None = None, suite: str = "default"):
    if suite not in SUITES:
        raise ValueError(f"Unknown benchmark suite {suite!r}; expected one of {sorted(SUITES)}.")
    shapes = SUITES["quick" if quick else suite]
    if shape_filter:
        shapes = tuple((name, shape) for name, shape in shapes if shape_filter in name)
    return shapes


def dry_run_results(quick: bool = False, shape_filter: str | None = None, exclude_variants: tuple[str, ...] = (), suite: str = "default") -> list[dict[str, object]]:
    """Build the complete benchmark result schema without importing CUDA libraries."""
    rows: list[dict[str, object]] = []
    variants = tuple(
        v for v in ("torch_unfused", "torch_compile_unfused", "fused_shape_aware", "fused_fixed_tile") if v not in exclude_variants
    )
    for workload in WORKLOADS:
        for shape_name, shape in _selected_shapes(quick, shape_filter, suite):
            m, n, k = shape
            for variant in variants:
                row: dict[str, object] = {
                    "workload": workload.name,
                    "shape_name": shape_name,
                    "m": m,
                    "n": n,
                    "k": k,
                    "variant": variant,
                    "time_ms": None,
                    "wall_time_ms": None,
                    "median_ms": None,
                    "p95_ms": None,
                    "iqr_ms": None,
                    "tflops": None,
                    "memory_gb_s": None,
                    "speedup_vs_unfused": None,
                    "kernel_launches": None,
                    "max_abs_error": None,
                    "mean_abs_error": None,
                    "max_rel_error": None,
                    "l2_rel_error": None,
                    "correctness_passed": None,
                    "error_message": "dry-run: CUDA execution not performed",
                }
                if variant == "fused_shape_aware":
                    row.update(asdict(choose_tile_config(m, n, k)))
                elif variant == "fused_fixed_tile":
                    row.update(asdict(fixed_tile_config()))
                rows.append(row)
    return rows


def run_benchmarks(
    output_dir: str | Path = "results",
    warmup: int = 10,
    repeats: int = 50,
    quick: bool = False,
    include_torch_compile: bool = False,
    shape_filter: str | None = None,
    dry_run: bool = False,
    exclude_variants: tuple[str, ...] = (),
    suite: str = "default",
    flush_cache: bool = False,
) -> list[dict[str, object]]:
    if dry_run:
        rows = dry_run_results(quick, shape_filter, exclude_variants, suite)
        write_results(rows, output_dir)
        return rows

    rows: list[dict[str, object]] = []
    for workload in WORKLOADS:
        for shape_name, shape in _selected_shapes(quick, shape_filter, suite):
            rows.extend(
                benchmark_one(workload, shape_name, shape, warmup, repeats, include_torch_compile, exclude_variants, flush_cache)
            )
    write_results(rows, output_dir)
    return rows
