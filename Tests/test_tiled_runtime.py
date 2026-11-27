import numpy as np
import pytest

from IR_Definition.ir import Graph
from KernelGenerate.runtime import FusedGemmKernel, gpu_runtime_available
from reference.executor import execute


def bias_relu_graph():
    g = Graph()
    a = g.input("A", (17, 31))
    b = g.input("B", (31, 23))
    bias = g.input("bias", (23,))
    g.set_outputs([g.relu(g.bias_add(g.matmul(a, b), bias))])
    return g


def test_kernel_object_builds_without_gpu_imports():
    kernel = FusedGemmKernel(bias_relu_graph())
    assert kernel.plan.shape == (17, 23, 31)
    assert "fused_gemm_kernel" in kernel.source
    assert kernel.config.block_m >= 16


@pytest.mark.skipif(not gpu_runtime_available(), reason="requires CUDA torch and triton")
def test_fused_kernel_matches_reference_on_gpu():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((17, 31), dtype=np.float32)
    b = rng.standard_normal((31, 23), dtype=np.float32)
    bias = rng.standard_normal((23,), dtype=np.float32)
    graph = bias_relu_graph()
    expected = execute(graph, {"A": a, "B": b, "bias": bias})[0]
    got = FusedGemmKernel(graph).run_numpy({"A": a, "B": b, "bias": bias})
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_runtime_can_dump_generated_source_without_gpu(tmp_path):
    kernel = FusedGemmKernel(bias_relu_graph(), debug_dump_dir=tmp_path)
    dumps = list(tmp_path.glob("fused_gemm_*.py"))
    assert len(dumps) == 1
    assert dumps[0].read_text() == kernel.source
