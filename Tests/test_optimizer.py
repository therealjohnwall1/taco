"""Optimizer tests: pass behavior and equivalence with the reference executor."""

import numpy as np

from IR_Definition.ir import Graph, OpType
from optimizer import optimize
from optimizer.manager import PassManager
from optimizer.passes import (
    AlgebraicSimplification,
    CommonSubexpressionElimination,
    ConstantFolding,
    DeadCodeElimination,
)
from reference.executor import execute


def rand(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_dce_removes_dead_node():
    g = Graph()
    a = g.input("A", (2, 2))
    b = g.input("B", (2, 2))
    live = g.add(a, b)
    g.multiply(a, b)
    g.set_outputs([live])
    assert len(g.nodes) == 2
    assert DeadCodeElimination().run(g)
    assert len(g.nodes) == 1
    assert g.nodes[0].op_type == OpType.ADD


def test_dce_keeps_diamond():
    g = Graph()
    c = g.matmul(g.input("A", (4, 3)), g.input("B", (3, 5)))
    g.set_outputs([g.add(c, g.relu(c))])
    assert not DeadCodeElimination().run(g)
    assert len(g.nodes) == 3


def test_constant_folding_add_relu():
    g = Graph()
    c1 = g.constant(np.ones((2, 2), np.float32))
    c2 = g.constant(np.full((2, 2), 2.0, np.float32))
    g.set_outputs([g.relu(g.add(c1, c2))])
    assert ConstantFolding().run(g)
    DeadCodeElimination().run(g)
    assert len(g.nodes) == 1
    assert g.nodes[0].op_type == OpType.CONSTANT
    (out,) = execute(g, {})
    np.testing.assert_allclose(out, np.full((2, 2), 3.0, np.float32))


def test_constant_folding_chain_matches_numpy():
    g = Graph()
    c = g.constant(np.array([[-1.0, 2.0]], np.float32))
    g.set_outputs([g.relu(c)])
    optimize(g)
    (out,) = execute(g, {})
    np.testing.assert_allclose(out, np.array([[0.0, 2.0]], np.float32))


def test_constant_folding_leaves_inputs_alone():
    g = Graph()
    a = g.input("A", (2, 2))
    b = g.input("B", (2, 2))
    g.set_outputs([g.add(a, b)])
    assert not ConstantFolding().run(g)
    assert len(g.nodes) == 1


def test_cse_merges_duplicate_matmul():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 4))
    c1 = g.matmul(a, b)
    c2 = g.matmul(a, b)
    g.set_outputs([g.add(c1, c2)])
    assert CommonSubexpressionElimination().run(g)
    assert len(g.nodes) == 2
    assert g.nodes[0].outputs[0] is g.nodes[1].inputs[0]
    assert g.nodes[0].outputs[0] is g.nodes[1].inputs[1]


def test_cse_commutative_add():
    g = Graph()
    x = g.input("X", (2, 2))
    y = g.input("Y", (2, 2))
    o1 = g.add(x, y)
    o2 = g.add(y, x)
    g.set_outputs([o1, o2])
    CommonSubexpressionElimination().run(g)
    assert len(g.nodes) == 1
    assert g.outputs[0] is g.outputs[1]


def test_cse_keeps_distinct_ops():
    g = Graph()
    x = g.input("X", (2, 2))
    y = g.input("Y", (2, 2))
    g.set_outputs([g.add(x, y), g.multiply(x, y)])
    assert not CommonSubexpressionElimination().run(g)
    assert len(g.nodes) == 2


def test_cse_dedups_constants():
    g = Graph()
    c1 = g.constant(np.ones((2, 2), np.float32))
    c2 = g.constant(np.ones((2, 2), np.float32))
    g.set_outputs([g.add(c1, c2)])
    CommonSubexpressionElimination().run(g)
    assert len(g.nodes) == 2


def test_optimize_matches_reference():
    g = Graph()
    a = g.input("A", (4, 3))
    b = g.input("B", (3, 5))
    bias = g.input("b", (5,))
    out = g.relu(g.bias_add(g.matmul(a, b), bias))
    g.set_outputs([out])
    # Add dead work and a duplicate matmul.
    dead_a = g.input("D", (2, 2))
    dead_b = g.input("E", (2, 2))
    g.multiply(dead_a, dead_b)
    dup = g.matmul(a, b)
    g.add(dup, dup)

    A, B, c = rand((4, 3), 1), rand((3, 5), 2), rand((5,), 3)
    D, E = rand((2, 2), 4), rand((2, 2), 5)
    feed = {"A": A, "B": B, "b": c, "D": D, "E": E}
    expected = execute(g, feed)

    optimize(g)
    got = execute(g, feed)
    np.testing.assert_allclose(
        got[0], expected[0], rtol=1e-5, atol=1e-6
    )
    assert len(g.nodes) <= 4


def test_optimize_lowered_graph():
    from DSL import Tensor, relu
    from IR_generator import lower_to_ir

    a = Tensor(np.zeros((4, 3), np.float32))
    b = Tensor(np.zeros((3, 5), np.float32))
    bias = Tensor(np.zeros((5,), np.float32))
    g = lower_to_ir(relu(a @ b + bias))
    A, B, c = rand((4, 3), 1), rand((3, 5), 2), rand((5,), 3)
    feed = {t.name: arr for t, arr in zip(g.inputs, [A, B, c])}
    expected = execute(g, feed)
    optimize(g)
    got = execute(g, feed)
    np.testing.assert_allclose(got[0], expected[0], rtol=1e-5, atol=1e-6)


def test_optimize_is_idempotent():
    g = Graph()
    c1 = g.constant(np.ones((2, 2), np.float32))
    c2 = g.constant(np.ones((2, 2), np.float32) * 2)
    g.set_outputs([g.add(g.add(c1, c2), g.add(c1, c2))])
    optimize(g)
    first = execute(g, {})[0].copy()
    manager = PassManager(
        [
            CommonSubexpressionElimination(),
            ConstantFolding(),
            DeadCodeElimination(),
        ]
    )
    assert not manager.run(g)
    second = execute(g, {})[0]
    np.testing.assert_array_equal(first, second)


def test_optimize_preserves_shapes_and_inputs():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (3, 4))
    g.set_outputs([g.matmul(a, b)])
    names_before = [t.name for t in g.inputs]
    optimize(g)
    assert [t.name for t in g.inputs] == names_before
    assert g.outputs[0].shape == (2, 4)
    assert g.outputs[0].dtype == "float32"
    A, B = rand((2, 3), 1), rand((3, 4), 2)
    (out,) = execute(g, {"A": A, "B": B})
    np.testing.assert_allclose(out, A @ B, rtol=1e-5, atol=1e-6)


def test_reshape_constant_folds():
    g = Graph()
    c = g.constant(np.arange(6, dtype=np.float32).reshape(2, 3))
    g.set_outputs([g.reshape(c, (3, 2))])
    optimize(g)
    (out,) = execute(g, {})
    np.testing.assert_array_equal(
        out, np.arange(6, dtype=np.float32).reshape(3, 2)
    )


def test_algebraic_simplification_removes_zero_add():
    g = Graph()
    x = g.input("X", (2, 2))
    zero = g.constant(np.zeros((2, 2), np.float32))
    g.set_outputs([g.add(x, zero)])
    assert AlgebraicSimplification().run(g)
    assert len(g.nodes) == 1
    assert g.outputs[0] is x


def test_algebraic_simplification_removes_multiply_by_one():
    g = Graph()
    x = g.input("X", (2, 2))
    one = g.constant(np.ones((2, 2), np.float32))
    y = g.multiply(x, one)
    out = g.relu(y)
    g.set_outputs([out])
    assert AlgebraicSimplification().run(g)
    assert len(g.nodes) == 2
    assert g.nodes[-1].inputs[0] is x


def test_default_optimizer_simplifies_and_preserves_result():
    g = Graph()
    x = g.input("X", (2, 2))
    zero = g.constant(np.zeros((2, 2), np.float32))
    g.set_outputs([g.add(x, zero)])
    optimize(g)
    (out,) = execute(g, {"X": np.ones((2, 2), np.float32)})
    np.testing.assert_allclose(out, np.ones((2, 2), np.float32))


def test_pass_manager_tracks_node_statistics_and_iterations():
    from optimizer import DeadCodeElimination, PassManager

    g = Graph()
    x = g.input("x", (2, 2))
    used = g.relu(x)
    unused = g.gelu(x)
    assert unused.name != used.name
    g.set_outputs([used])
    manager = PassManager([DeadCodeElimination()])
    assert manager.run(g)
    assert manager.stats[0].pass_name == "dce"
    assert manager.stats[0].nodes_removed == 1
    assert manager.stats[-1].iteration == 1


def test_pass_manager_rejects_nonpositive_iteration_bound():
    from optimizer import PassManager

    try:
        PassManager([]).run(Graph(), max_iter=0)
    except ValueError as exc:
        assert "max_iter" in str(exc)
    else:
        raise AssertionError("expected max_iter validation")
