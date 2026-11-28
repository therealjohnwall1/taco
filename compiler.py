"""Public end-to-end compiler pipeline API.

The pipeline is intentionally small and explicit: Graph IR in, optional default
optimizer, scoped GEMM-epilogue fusion matching, tiled Triton source generation,
then execution on CUDA when available or through the NumPy reference backend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import numpy as np

from IR_Definition.ir import Graph
from KernelGenerate.fusion import GemmEpiloguePlan, UnsupportedFusionError, match_gemm_epilogue
from KernelGenerate.runtime import FusedGemmKernel, gpu_runtime_available
from KernelGenerate.tiled_generate import generate_tiled_kernel_source
from KernelGenerate.tiling import TileConfig, choose_tile_config
from optimizer import optimize
from reference.executor import execute


@dataclass(frozen=True)
class PipelineTrace:
    """Wall-time breakdown for compiler pipeline stages."""

    stage_times_ms: dict[str, float] = field(default_factory=dict)

    def record(self, stage: str, started: float) -> None:
        self.stage_times_ms[stage] = (time.perf_counter() - started) * 1e3


@dataclass(frozen=True)
class CompileArtifact:
    """Artifacts and diagnostics produced by compiling one graph."""

    graph: Graph
    backend: str
    fusion_plan: GemmEpiloguePlan | None
    tile_config: TileConfig | None
    triton_source: str | None
    fusion_error: str | None = None
    trace: PipelineTrace | None = None


    def to_dict(self, include_source: bool = False) -> dict[str, Any]:
        """Export compile diagnostics in a JSON-serializable structure."""
        data: dict[str, Any] = {
            "backend": self.backend,
            "fusion_error": self.fusion_error,
            "tile_config": None if self.tile_config is None else {
                "block_m": self.tile_config.block_m,
                "block_n": self.tile_config.block_n,
                "block_k": self.tile_config.block_k,
                "num_warps": self.tile_config.num_warps,
                "num_stages": self.tile_config.num_stages,
            },
            "stage_times_ms": {} if self.trace is None else dict(self.trace.stage_times_ms),
        }
        if include_source:
            data["triton_source"] = self.triton_source
        return data

    def summary(self) -> str:
        """Return a compact human-readable compilation summary."""
        parts = [f"backend={self.backend}"]
        if self.tile_config is not None:
            tile = self.tile_config
            parts.append(f"tile={tile.block_m}x{tile.block_n}x{tile.block_k}")
        if self.fusion_plan is not None:
            parts.append(f"epilogues={len(self.fusion_plan.epilogues)}")
        if self.fusion_error:
            parts.append(f"fusion_error={self.fusion_error}")
        return ", ".join(parts)


@dataclass(frozen=True)
class ExecutionResult:
    """Outputs plus the artifact that produced them."""

    outputs: list[np.ndarray]
    backend: str
    artifact: CompileArtifact


def compile_module(
    graph: Graph,
    *,
    optimize_graph: bool = True,
    fuse: bool = True,
    tile_config: TileConfig | None = None,
) -> CompileArtifact:
    """Compile a graph into inspectable artifacts without requiring CUDA.

    Fusion is scoped to the supported GEMM epilogue contract. Unsupported DAGs
    still compile as reference-executor artifacts instead of silently producing
    incorrect Triton code.
    """
    trace = PipelineTrace()
    if optimize_graph:
        started = time.perf_counter()
        optimize(graph)
        trace.record("optimize", started)
    if not fuse:
        return CompileArtifact(graph, "reference", None, None, None, trace=trace)
    started = time.perf_counter()
    try:
        plan = match_gemm_epilogue(graph)
    except UnsupportedFusionError as exc:
        trace.record("fusion_match", started)
        return CompileArtifact(graph, "reference", None, None, None, str(exc), trace)
    trace.record("fusion_match", started)
    started = time.perf_counter()
    config = (tile_config or choose_tile_config(*plan.shape)).validate()
    source = generate_tiled_kernel_source(plan, config)
    trace.record("tile_select_and_codegen", started)
    return CompileArtifact(graph, "triton", plan, config, source, trace=trace)


def _cuda_ready() -> bool:
    if not gpu_runtime_available():
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def compile_and_run(
    graph: Graph,
    inputs: dict[str, np.ndarray],
    *,
    device: str = "auto",
    optimize_graph: bool = True,
    fuse: bool = True,
    tile_config: TileConfig | None = None,
    verbose: bool = False,
) -> ExecutionResult:
    """Compile and execute a graph, using CUDA only when it is really available.

    ``device='auto'`` falls back to the reference executor on CPU-only machines.
    ``device='cuda'`` is strict and raises when CUDA execution is unavailable.
    ``device='cpu'`` always uses the NumPy reference backend.
    """
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    artifact = compile_module(
        graph,
        optimize_graph=optimize_graph,
        fuse=fuse,
        tile_config=tile_config,
    )

    use_cuda = artifact.backend == "triton" and device in {"auto", "cuda"} and _cuda_ready()
    if use_cuda:
        kernel = FusedGemmKernel(graph, artifact.tile_config)
        result = ExecutionResult(kernel.run_numpy(inputs), "triton-cuda", artifact)
    elif device == "cuda":
        raise RuntimeError("CUDA execution requested, but torch/CUDA or a supported fused graph is unavailable")
    else:
        result = ExecutionResult(execute(graph, inputs), "reference-cpu", artifact)
    if verbose:
        print(f"compile: {artifact.summary()}")
        print(f"execute: backend={result.backend}")
        if artifact.trace:
            stages = ", ".join(f"{name}={ms:.3f}ms" for name, ms in artifact.trace.stage_times_ms.items())
            print(f"trace: {stages}")
    return result
