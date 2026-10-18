"""Integration tests: DSL Tensor DAG -> IR_generator.lower_to_ir -> Graph IR."""

import numpy as np
import pytest

from DSL import Tensor, gelu, relu
from IR_Definition.ir import Device, OpType
from IR_generator import lower_to_ir


def _t(shape):
    return Tensor(np.zeros(shape, dtype=np.float32))


def test_lower_matmul():
    a = _t((2, 3))
    b = _t((3, 4))
    y = a @ b
    g = lower_to_ir(y)
    assert len(g.inputs) == 2
    assert len(g.nodes) == 1
    assert g.nodes[0].op_type == OpType.MATMUL
    assert g.outputs[0].shape == (2, 4)
    assert g.outputs == [g.nodes[0].outputs[0]]


def test_lower_matmul_bias():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    y = a @ b + bias
    g = lower_to_ir(y)
    assert [n.op_type for n in g.nodes] == [OpType.MATMUL, OpType.BIAS_ADD]
    assert g.outputs[0].shape == (4, 5)


def test_lower_matmul_bias_relu():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    y = relu(a @ b + bias)
    g = lower_to_ir(y)
    assert [n.op_type for n in g.nodes] == [
        OpType.MATMUL, OpType.BIAS_ADD, OpType.RELU,
    ]
    assert g.outputs[0].shape == (4, 5)


def test_lower_matmul_bias_gelu():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    y = gelu(a @ b + bias)
    g = lower_to_ir(y)
    assert [n.op_type for n in g.nodes] == [
        OpType.MATMUL, OpType.BIAS_ADD, OpType.GELU,
    ]


def test_lower_elementwise_add():
    a = _t((4, 4))
    b = _t((4, 4))
    y = a + b
    g = lower_to_ir(y)
    assert len(g.nodes) == 1
    assert g.nodes[0].op_type == OpType.ADD


def test_lower_multiply():
    a = _t((4, 4))
    b = _t((4, 4))
    y = a * b
    g = lower_to_ir(y)
    assert len(g.nodes) == 1
    assert g.nodes[0].op_type == OpType.MULTIPLY


def test_lower_diamond_shares_matmul():
    a = _t((4, 3))
    b = _t((3, 5))
    c = a @ b
    y = c + relu(c)
    g = lower_to_ir(y)
    matmuls = [n for n in g.nodes if n.op_type == OpType.MATMUL]
    assert len(matmuls) == 1
    c_ir = matmuls[0].outputs[0]
    # Both consumers reuse the same IR TensorValue object.
    relu_node = next(n for n in g.nodes if n.op_type == OpType.RELU)
    add_node = next(n for n in g.nodes if n.op_type == OpType.ADD)
    assert relu_node.inputs[0] is c_ir
    assert c_ir in add_node.inputs


def test_lower_reused_input_single_graph_input():
    a = _t((4, 4))
    b = _t((4, 4))
    y1 = a + b
    y2 = a * b
    g = lower_to_ir([y1, y2])
    assert len(g.inputs) == 2
    assert len(g.outputs) == 2


def test_lower_bias_reverse_order():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    y = bias + (a @ b)
    g = lower_to_ir(y)
    assert [n.op_type for n in g.nodes] == [OpType.MATMUL, OpType.BIAS_ADD]
    bias_node = g.nodes[1]
    assert bias_node.inputs[0].shape == (4, 5)
    assert bias_node.inputs[1].shape == (5,)
    assert g.outputs[0].shape == (4, 5)


def test_lower_unsupported_broadcast_raises():
    a = _t((8, 1))
    b = _t((8, 16))
    y = a + b  # DSL allows NumPy-style broadcast to (8, 16).
    assert y.shape == (8, 16)
    with pytest.raises(ValueError, match="not supported"):
        lower_to_ir(y)


def test_lower_string_output():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    y = relu(a @ b + bias)
    g = lower_to_ir(y, device=Device.CUDA)
    s = str(g)
    assert "MatMul" in s
    assert "BiasAdd" in s
    assert "ReLU" in s


def test_lower_accepts_single_and_list_outputs():
    a = _t((2, 3))
    b = _t((3, 4))
    y = a @ b
    g1 = lower_to_ir(y)
    g2 = lower_to_ir([y])
    assert len(g1.outputs) == 1 and len(g2.outputs) == 1
    assert g1.outputs[0].shape == (2, 4)
