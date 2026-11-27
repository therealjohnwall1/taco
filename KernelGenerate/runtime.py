"""Host-side execution for generated tiled fused GEMM kernels."""

from __future__ import annotations

import hashlib
import linecache
import time
from collections import OrderedDict
from pathlib import Path
from typing import Mapping

import numpy as np

from KernelGenerate.fusion import GemmEpiloguePlan, match_gemm_epilogue
from KernelGenerate.tiled_generate import generate_tiled_kernel_source
from KernelGenerate.tiling import TileConfig, choose_tile_config


_KERNEL_CACHE: OrderedDict[str, tuple[object, object, object]] = OrderedDict()
_KERNEL_CACHE_LIMIT = 128


def clear_kernel_cache() -> None:
    """Clear cached compiled kernels, primarily for tests and memory pressure."""
    _KERNEL_CACHE.clear()


class GpuDependencyError(RuntimeError):
    """Raised when torch, Triton, or a CUDA device is unavailable."""


def _import_gpu_runtime():
    try:
        import torch
        import triton
    except ImportError as exc:
        raise GpuDependencyError(
            "GPU execution requires the optional dependencies in requirements-gpu.txt."
        ) from exc
    if not torch.cuda.is_available():
        raise GpuDependencyError("GPU execution requires a CUDA-capable NVIDIA GPU.")
    return torch, triton


def gpu_runtime_available() -> bool:
    try:
        _import_gpu_runtime()
    except GpuDependencyError:
        return False
    return True


class FusedGemmKernel:
    """Compiled executor for one statically shaped GEMM epilogue graph."""

    def __init__(self, graph, config: TileConfig | None = None, debug_dump_dir: str | Path | None = None):
        self.plan: GemmEpiloguePlan = match_gemm_epilogue(graph)
        self.config = (config or choose_tile_config(*self.plan.shape)).validate()
        self.source = generate_tiled_kernel_source(self.plan, self.config)
        if debug_dump_dir is not None:
            dump_dir = Path(debug_dump_dir)
            dump_dir.mkdir(parents=True, exist_ok=True)
            shape = "x".join(str(dim) for dim in self.plan.shape)
            (dump_dir / f"fused_gemm_{shape}.py").write_text(self.source)
        self._kernel = None
        self._triton = None
        self._torch = None
        self.compile_time_ms: float | None = None
        self._output_buffer = None
        self.launch_count = 0

    def compile(self) -> "FusedGemmKernel":
        if self._kernel is not None:
            return self
        compile_started = time.perf_counter()
        key = hashlib.sha256(self.source.encode()).hexdigest()
        if key in _KERNEL_CACHE:
            self._kernel, self._torch, self._triton = _KERNEL_CACHE[key]
            _KERNEL_CACHE.move_to_end(key)
            self.compile_time_ms = (time.perf_counter() - compile_started) * 1e3
            return self

        torch, triton = _import_gpu_runtime()
        namespace = {"__name__": "generated_fused_gemm"}
        filename = f"<generated_fused_gemm_{abs(hash(self.source))}>"
        linecache.cache[filename] = (
            len(self.source),
            None,
            self.source.splitlines(keepends=True),
            filename,
        )
        exec(compile(self.source, filename, "exec"), namespace)
        self._kernel = namespace["fused_gemm_kernel"]
        self._torch = torch
        self._triton = triton
        _KERNEL_CACHE[key] = (self._kernel, torch, triton)
        if len(_KERNEL_CACHE) > _KERNEL_CACHE_LIMIT:
            _KERNEL_CACHE.popitem(last=False)
        self.compile_time_ms = (time.perf_counter() - compile_started) * 1e3
        return self

    def _prepare_torch_inputs(self, inputs: Mapping[str, object]) -> dict[str, object]:
        torch = self._torch
        assert torch is not None
        prepared = {}
        for want in self.plan.graph.inputs:
            if want.name not in inputs:
                raise ValueError(f"Missing graph input {want.name!r}.")
            value = inputs[want.name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{want.name} must be a torch.Tensor, got {type(value).__name__}.")
            if tuple(value.shape) != tuple(want.shape):
                raise ValueError(f"{want.name} must have shape {want.shape}, got {tuple(value.shape)}.")
            if value.dtype != torch.float32:
                raise ValueError(f"{want.name} must be float32, got {value.dtype}.")
            if not value.is_cuda:
                raise ValueError(f"{want.name} must be a CUDA tensor.")
            prepared[want.name] = value.contiguous()
        return prepared

    def run_torch(self, inputs: Mapping[str, object]):
        """Run the fused kernel and return a CUDA torch tensor."""
        self.compile()
        torch = self._torch
        triton = self._triton
        assert torch is not None and triton is not None
        prepared = self._prepare_torch_inputs(inputs)

        m, n, _k = self.plan.shape
        a = prepared[self.plan.lhs.name]
        b = prepared[self.plan.rhs.name]
        epilogues = [prepared[t.name] for t in self.plan.epilogue_inputs]
        if (
            self._output_buffer is None
            or tuple(self._output_buffer.shape) != (m, n)
            or self._output_buffer.device != a.device
        ):
            self._output_buffer = torch.empty((m, n), device=a.device, dtype=torch.float32)
        out = self._output_buffer
        grid = (
            triton.cdiv(m, self.config.block_m),
            triton.cdiv(n, self.config.block_n),
        )
        self.launch_count += 1
        self._kernel[grid](
            a,
            b,
            out,
            *epilogues,
            BLOCK_M=self.config.block_m,
            BLOCK_N=self.config.block_n,
            BLOCK_K=self.config.block_k,
            num_warps=self.config.num_warps,
            num_stages=self.config.num_stages,
        )
        return out

    def run_numpy(self, inputs: Mapping[str, np.ndarray]) -> np.ndarray:
        """Run the fused kernel from NumPy inputs and copy the result back."""
        self.compile()
        torch = self._torch
        assert torch is not None
        torch_inputs = {}
        for want in self.plan.graph.inputs:
            if want.name not in inputs:
                raise ValueError(f"Missing graph input {want.name!r}.")
            arr = inputs[want.name]
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{want.name} must be np.ndarray, got {type(arr).__name__}.")
            if arr.dtype != np.float32:
                raise ValueError(f"{want.name} must be float32, got {arr.dtype}.")
            torch_inputs[want.name] = torch.from_numpy(np.ascontiguousarray(arr)).cuda()
        result = self.run_torch(torch_inputs)
        torch.cuda.synchronize()
        return result.detach().cpu().numpy()


def execute_fused(graph, inputs: Mapping[str, np.ndarray], config: TileConfig | None = None) -> np.ndarray:
    """Convenience one-shot fused execution API."""
    return FusedGemmKernel(graph, config).run_numpy(inputs)
