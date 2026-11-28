from IR_Definition.ir import Graph
from KernelGenerate.fusion import match_gemm_epilogue
from KernelGenerate.tiled_generate import generate_tiled_kernel
from KernelGenerate.tiling import TileConfig


def bias_gelu_graph():
    g = Graph()
    a = g.input("A", (17, 31))
    b = g.input("B", (31, 23))
    bias = g.input("bias", (23,))
    g.set_outputs([g.gelu(g.bias_add(g.matmul(a, b), bias))])
    return g


def test_generates_tiled_kernel_with_static_shapes():
    src = generate_tiled_kernel(bias_gelu_graph())
    compile(src, "<generated-tiled>", "exec")
    assert "def fused_gemm_kernel(a_ptr, b_ptr, out_ptr, ep0_ptr" in src
    assert "for k0 in range(0, 31, BLOCK_K):" in src
    assert "tl.dot(a, b" in src
    assert "tl.sigmoid" in src
    assert "ep0_ptr + offs_n" in src


def test_generated_source_reflects_explicit_config():
    src = generate_tiled_kernel(
        bias_gelu_graph(),
        TileConfig(block_m=16, block_n=32, block_k=16, num_warps=2, num_stages=2),
    )
    compile(src, "<generated-tiled>", "exec")
    assert "BLOCK_M: tl.constexpr" in src
    assert "BLOCK_N: tl.constexpr" in src


def test_matrix_epilogue_input_uses_output_tile_indexing():
    g = Graph()
    a = g.input("A", (8, 8))
    b = g.input("B", (8, 8))
    residual = g.input("R", (8, 8))
    g.set_outputs([g.add(g.matmul(a, b), residual)])
    src = generate_tiled_kernel(g)
    assert f"ep0_ptr + offs_m[:, None] * 8 + offs_n[None, :]" in src
    compile(src, "<generated-tiled>", "exec")


def test_plan_shape_is_forwarded_to_source():
    plan = match_gemm_epilogue(bias_gelu_graph())
    assert plan.shape == (17, 23, 31)
