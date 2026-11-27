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


def _time_cuda(fn: Callable[[], object], torch, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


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


def _max_abs_error(got, expected, torch) -> float:
    return float(torch.max(torch.abs(got - expected)).detach().cpu().item())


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
            "speedup_vs_unfused": None,
            "kernel_launches": None,
            "max_abs_error": None,
            "error_message": None,
        }
        if config is not None:
            row.update(asdict(config))
        try:
            got = fn()
            torch.cuda.synchronize()
            row["max_abs_error"] = _max_abs_error(got, expected, torch)
            elapsed = _time_cuda(fn, torch, warmup, repeats)
            row["time_ms"] = elapsed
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
        torch, _triton = _import_gpu_runtime()
        torch_meta = {
            "torch_version": torch.__version__,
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


def run_benchmarks(
    output_dir: str | Path = "results",
    warmup: int = 10,
    repeats: int = 50,
    quick: bool = False,
) -> list[dict[str, object]]:
    shapes = QUICK_SHAPES if quick else DEFAULT_SHAPES
    rows: list[dict[str, object]] = []
    for workload in WORKLOADS:
        for shape_name, shape in shapes:
            rows.extend(benchmark_one(workload, shape_name, shape, warmup, repeats))
    write_results(rows, output_dir)
    return rows
