"""Reference executor tests: numerical correctness and lowering integration."""

import numpy as np

import pytest

from DSL import Tensor, gelu, relu
from IR_Definition.ir import Graph
from IR_generator import lower_to_ir
from reference.executor import execute


def rand(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def feed_by_shape(graph, arrays):
    by_shape = {tuple(a.shape): a for a in arrays}
    return {t.name: by_shape[tuple(t.shape)] for t in graph.inputs}


def matmul_graph():
    g = Graph()
    out = g.matmul(g.input("A", (2, 3)), g.input("B", (3, 4)))
    g.set_outputs([out])
    return g


def fusion_graph():
    g = Graph()
    a = g.input("A", (4, 3))
    b = g.input("B", (3, 5))
    bias = g.input("b", (5,))
    g.set_outputs([g.relu(g.bias_add(g.matmul(a, b), bias))])
    return g


def add_graph():
    g = Graph()
    out = g.add(g.input("A", (2, 2)), g.input("B", (2, 2)))
    g.set_outputs([out])
    return g


def test_execute_matmul_matches_numpy():
    A, B = rand((2, 3), 1), rand((3, 4), 2)
    (out,) = execute(matmul_graph(), {"A": A, "B": B})
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(out, A @ B, rtol=1e-5, atol=1e-6)


def test_execute_matmul_bias_relu():
    A, B, c = rand((4, 3), 1), rand((3, 5), 2), rand((5,), 3)
    (out,) = execute(fusion_graph(), {"A": A, "B": B, "b": c})
    np.testing.assert_allclose(out, np.maximum(A @ B + c, 0).astype(np.float32), rtol=1e-5, atol=1e-6)


def test_execute_elementwise_ops():
    g = Graph()
    x = g.input("X", (3, 3))
    y = g.input("Y", (3, 3))
    g.set_outputs([g.add(x, y), g.multiply(x, y)])
    X, Y = rand((3, 3), 4), rand((3, 3), 5)
    add_out, mul_out = execute(g, {"X": X, "Y": Y})
    np.testing.assert_allclose(add_out, X + Y, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(mul_out, X * Y, rtol=1e-6, atol=1e-7)


def test_execute_gelu_matches_tanh_approx():
    g = Graph()
    x = g.input("X", (2, 5))
    g.set_outputs([g.gelu(x)])
    X = rand((2, 5), 6)
    (out,) = execute(g, {"X": X})
    ref64 = 0.5 * X.astype(np.float64) * (
        1 + np.tanh(np.sqrt(2 / np.pi) * (X.astype(np.float64) + 0.044715 * X.astype(np.float64) ** 3))
    )
    np.testing.assert_allclose(out.astype(np.float64), ref64, rtol=1e-5, atol=1e-6)


def test_execute_diamond_reuses_value():
    g = Graph()
    a = g.input("A", (4, 3))
    b = g.input("B", (3, 5))
    c = g.matmul(a, b)
    g.set_outputs([g.add(c, g.relu(c))])
    A, B = rand((4, 3), 7), rand((3, 5), 8)
    (out,) = execute(g, {"A": A, "B": B})
    C = A @ B
    np.testing.assert_allclose(out, (C + np.maximum(C, 0)).astype(np.float32), rtol=1e-5, atol=1e-6)


def test_execute_reshape():
    g = Graph()
    a = g.input("A", (2, 6))
    g.set_outputs([g.reshape(a, (3, 4))])
    A = rand((2, 6), 9)
    (out,) = execute(g, {"A": A})
    assert out.shape == (3, 4)
    np.testing.assert_array_equal(out.reshape(2, 6), A)


def test_execute_lowered_dsl_graph():
    a = Tensor(np.zeros((4, 3), np.float32))
    b = Tensor(np.zeros((3, 5), np.float32))
    bias = Tensor(np.zeros((5,), np.float32))
    g = lower_to_ir(relu(a @ b + bias))
    assert len(g.outputs) == 1
    by_shape = {(4, 3): rand((4, 3), 10), (3, 5): rand((3, 5), 11), (5,): rand((5,), 12)}
    feed = {t.name: by_shape[tuple(t.shape)] for t in g.inputs}
    (out,) = execute(g, feed)
    A, B, c = by_shape[(4, 3)], by_shape[(3, 5)], by_shape[(5,)]
    np.testing.assert_allclose(out, np.maximum(A @ B + c, 0).astype(np.float32), rtol=1e-5, atol=1e-6)


def test_execute_lowered_gelu_graph():
    a = Tensor(np.zeros((2, 3), np.float32))
    b = Tensor(np.zeros((3, 2), np.float32))
    g = lower_to_ir(gelu(a @ b))
    by_shape = {(2, 3): rand((2, 3), 13), (3, 2): rand((3, 2), 14)}
    feed = {t.name: by_shape[tuple(t.shape)] for t in g.inputs}
    (out,) = execute(g, feed)
    assert out.shape == (2, 2)
    assert out.dtype == np.float32


def _two_by_two():
    g = Graph()
    a = g.input("A", (2, 2))
    b = g.input("B", (2, 2))
    g.set_outputs([g.add(a, b)])
    return g


def test_execute_rejects_missing_and_extra_inputs():
    g = _two_by_two()
    with pytest.raises(ValueError, match="missing"):
        execute(g, {"A": rand((2, 2), 0)})
    with pytest.raises(ValueError, match="unexpected"):
        execute(g, {"A": rand((2, 2), 0), "B": rand((2, 2), 1), "C": rand((2, 2), 2)})


def test_execute_rejects_bad_input_values():
    g = _two_by_two()
    good = {"A": rand((2, 2), 0), "B": rand((2, 2), 1)}
    bad_dtype = dict(good, B=np.zeros((2, 2), np.float64))
    with pytest.raises(ValueError, match="float32"):
        execute(g, bad_dtype)
    bad_shape = dict(good, B=rand((2, 3), 1))
    with pytest.raises(ValueError, match="shape"):
        execute(g, bad_shape)
    bad_type = dict(good, B=[[1.0]])
    with pytest.raises(TypeError, match="np.ndarray"):
        execute(g, bad_type)
    with pytest.raises(TypeError):
        execute(g, [1, 2])


def test_execute_rejects_outputless_graph():
    g = Graph()
    g.input("A", (2, 2))
    with pytest.raises(ValueError, match="no outputs"):
        execute(g, {"A": rand((2, 2), 0)})


def test_execute_passthrough_input_output():
    g = Graph()
    a = g.input("A", (2, 2))
    g.set_outputs([a])
    A = rand((2, 2), 0)
    (out,) = execute(g, {"A": A})
    np.testing.assert_array_equal(out, A)


def test_execute_results_are_independent_copies():
    g = _two_by_two()
    feed = {"A": rand((2, 2), 0), "B": rand((2, 2), 1)}
    first = execute(g, feed)[0]
    first[:] = 0
    second = execute(g, feed)[0]
    np.testing.assert_allclose(second, feed["A"] + feed["B"], rtol=1e-6, atol=1e-7)
