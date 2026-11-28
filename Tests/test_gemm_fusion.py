import numpy as np
import pytest

from IR_Definition.ir import Graph, OpType
from KernelGenerate.fusion import UnsupportedFusionError, match_gemm_epilogue


def bias_relu_graph():
    g = Graph()
    a = g.input("A", (4, 3))
    b = g.input("B", (3, 5))
    bias = g.input("bias", (5,))
    g.set_outputs([g.relu(g.bias_add(g.matmul(a, b), bias))])
    return g


def test_matches_matmul_bias_relu_chain():
    plan = match_gemm_epilogue(bias_relu_graph())
    assert plan.shape == (4, 5, 3)
    assert [op.node.op_type for op in plan.epilogues] == [OpType.BIAS_ADD, OpType.RELU]
    assert [t.name for t in plan.epilogue_inputs] == ["bias"]


def test_matches_plain_matmul():
    g = Graph()
    out = g.matmul(g.input("A", (2, 3)), g.input("B", (3, 4)))
    g.set_outputs([out])
    plan = match_gemm_epilogue(g)
    assert plan.epilogues == ()
    assert plan.shape == (2, 4, 3)


def test_matches_matrix_epilogue_operand_once():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 2))
    residual = g.input("R", (2, 2))
    mm = g.matmul(a, b)
    added = g.add(mm, residual)
    g.set_outputs([g.multiply(added, residual)])
    plan = match_gemm_epilogue(g)
    assert [op.node.op_type for op in plan.epilogues] == [OpType.ADD, OpType.MULTIPLY]
    assert [t.name for t in plan.epilogue_inputs] == ["R"]


def test_rejects_multiple_outputs():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 2))
    out = g.matmul(a, b)
    g.set_outputs([out, g.relu(out)])
    with pytest.raises(UnsupportedFusionError, match="exactly one"):
        match_gemm_epilogue(g)


def test_rejects_nodes_outside_chain():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 2))
    out = g.matmul(a, b)
    g.multiply(out, out)
    g.set_outputs([g.relu(out)])
    with pytest.raises(UnsupportedFusionError, match="outside"):
        match_gemm_epilogue(g)


def test_rejects_constant_epilogue_operand():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 2))
    c = g.constant(np.ones((2, 2), dtype=np.float32))
    g.set_outputs([g.add(g.matmul(a, b), c)])
    with pytest.raises(UnsupportedFusionError):
        match_gemm_epilogue(g)


def test_rejects_reshape_chain():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 2))
    g.set_outputs([g.reshape(g.matmul(a, b), (4, 1))])
    with pytest.raises(UnsupportedFusionError, match="reshape|does not start"):
        match_gemm_epilogue(g)


def test_fusion_analysis_reports_match_without_exception():
    from KernelGenerate.fusion import analyze_fusion

    analysis = analyze_fusion(bias_relu_graph())
    assert analysis.matched
    assert analysis.reason is None
    assert analysis.plan is not None


def test_fusion_analysis_reports_rejection_reason():
    from KernelGenerate.fusion import analyze_fusion

    g = Graph()
    a = g.input("A", (4, 4))
    b = g.input("B", (4, 4))
    left = g.matmul(a, b)
    right = g.matmul(b, a)
    g.set_outputs([g.add(left, right)])
    analysis = analyze_fusion(g)
    assert not analysis.matched
    assert analysis.plan is None
    assert "not a supported fused GEMM" in analysis.reason


def test_fusion_pattern_enum_reflects_epilogue_chain():
    from KernelGenerate.fusion import FusionPattern, match_gemm_epilogue

    assert match_gemm_epilogue(bias_relu_graph()).pattern == FusionPattern.MATMUL_BIAS_RELU
    g = Graph()
    a = g.input("A", (4, 8))
    b = g.input("B", (8, 3))
    bias = g.input("bias", (3,))
    g.set_outputs([g.gelu(g.bias_add(g.matmul(a, b), bias))])
    assert match_gemm_epilogue(g).pattern == FusionPattern.MATMUL_BIAS_GELU


def test_residual_branch_is_rejected_for_scoped_fusion():
    g = Graph()
    x = g.input("x", (4, 8))
    w1 = g.input("w1", (8, 8))
    w2 = g.input("w2", (8, 4))
    hidden = g.relu(g.matmul(x, w1))
    projected = g.matmul(hidden, w2)
    residual = g.add(projected, x if projected.shape == x.shape else g.matmul(x, w2))
    g.set_outputs([residual])
    try:
        match_gemm_epilogue(g)
    except UnsupportedFusionError:
        pass
    else:
        raise AssertionError("residual branch should not fuse")


def test_shared_bias_across_layers_is_not_silently_fused():
    g = Graph()
    x = g.input("x", (4, 8))
    w1 = g.input("w1", (8, 8))
    w2 = g.input("w2", (8, 8))
    bias = g.input("bias", (8,))
    hidden = g.bias_add(g.matmul(x, w1), bias)
    out = g.bias_add(g.matmul(g.relu(hidden), w2), bias)
    g.set_outputs([out])
    try:
        match_gemm_epilogue(g)
    except UnsupportedFusionError:
        pass
    else:
        raise AssertionError("shared multi-layer bias graph is outside scoped fusion")
