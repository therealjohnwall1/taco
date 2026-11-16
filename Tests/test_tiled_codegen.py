from IR_Definition.ir import Graph
from KernelGenerate.fusion import match_gemm_epilogue
from KernelGenerate.tiled_generate import generate_tiled_kernel, generate_tiled_kernel_source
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


def test_generated_kernel_header_matches_selected_tile_config():
    plan = match_gemm_epilogue(bias_gelu_graph())
    config = TileConfig(32, 64, 16, 4, 2)
    src = generate_tiled_kernel_source(plan, config)
    assert "# shape: M=17, N=23, K=31" in src
    assert "# tile: BLOCK_M=32, BLOCK_N=64, BLOCK_K=16, num_warps=4, num_stages=2" in src


def test_alignment_hints_only_emit_for_divisible_shapes():
    divisible = Graph()
    a = divisible.input("A", (64, 32))
    b = divisible.input("B", (32, 64))
    divisible.set_outputs([divisible.matmul(a, b)])
    src = generate_tiled_kernel_source(match_gemm_epilogue(divisible), TileConfig(32, 32, 16, 4, 2))
    assert "tl.max_contiguous(tl.multiple_of(offs_m" in src
    compile(src, "<generated>", "exec")

    irregular = Graph()
    a = irregular.input("A", (65, 31))
    b = irregular.input("B", (31, 67))
    irregular.set_outputs([irregular.matmul(a, b)])
    src = generate_tiled_kernel_source(match_gemm_epilogue(irregular), TileConfig(32, 32, 16, 4, 2))
    assert "tl.max_contiguous" not in src
    compile(src, "<generated>", "exec")


def test_standalone_elementwise_kernel_generation():
    from IR_Definition.ir import OpType
    from KernelGenerate.elementwise_generate import generate_elementwise_kernel_source

    for op in (OpType.BIAS_ADD, OpType.RELU, OpType.GELU):
        src = generate_elementwise_kernel_source(op, (8, 16))
        compile(src, "<elementwise>", "exec")
        assert "tl.program_id" in src
    assert "bias_ptr" in generate_elementwise_kernel_source(OpType.BIAS_ADD, (8, 16))


def test_codegen_options_customize_name_and_metadata():
    from KernelGenerate.tiled_generate import CodegenOptions

    plan = match_gemm_epilogue(bias_gelu_graph())
    src = generate_tiled_kernel_source(
        plan,
        TileConfig(32, 64, 16, 4, 2),
        CodegenOptions(kernel_name="debug_kernel", emit_metadata=False),
    )
    assert "def debug_kernel" in src
    assert "# shape:" not in src
    compile(src, "<generated>", "exec")


def test_tiled_gemm_handles_k_not_divisible_by_block():
    g = Graph()
    a = g.input("A", (17, 29))
    b = g.input("B", (29, 11))
    g.set_outputs([g.matmul(a, b)])
    src = generate_tiled_kernel_source(match_gemm_epilogue(g), TileConfig(16, 16, 16, 2, 2))
    compile(src, "<generated>", "exec")
    assert "offs_k[None, :] < 29" in src
    assert "mask=b_mask" in src
