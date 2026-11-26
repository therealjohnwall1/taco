import numpy as np

from DSL import Tensor, OpType as DslOpType, linear
from IR_generator.lower import lower_to_ir
from IR_Definition.ir import OpType


def tensor(shape):
    return Tensor(np.zeros(shape, dtype=np.float32))


def test_linear_builds_matmul_add_chain():
    y = linear(tensor((4, 3)), tensor((3, 5)), tensor((5,)))
    assert y.shape == (4, 5)
    graph = lower_to_ir(y)
    assert [node.op_type for node in graph.nodes if node.op_type != OpType.CONSTANT] == [
        OpType.MATMUL,
        OpType.BIAS_ADD,
    ]


def test_sequential_composes_two_linear_layers():
    from DSL import Sequential, gelu

    w1 = tensor((3, 4))
    b1 = tensor((4,))
    w2 = tensor((4, 2))
    b2 = tensor((2,))
    model = Sequential(
        lambda x: gelu(linear(x, w1, b1)),
        lambda x: linear(x, w2, b2),
    )
    y = model(tensor((8, 3)))
    assert y.shape == (8, 2)
    assert y.op.value == "add"


def test_ffn_block_shapes_and_lowering():
    from DSL import ffn_block

    y = ffn_block(tensor((4, 3)), tensor((3, 8)), tensor((8,)), tensor((8, 2)), tensor((2,)))
    assert y.shape == (4, 2)
    graph = lower_to_ir(y)
    op_names = [node.op_type.value for node in graph.nodes]
    assert op_names.count("matmul") == 2
    assert op_names.count("gelu") == 1
