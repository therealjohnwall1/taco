import numpy as np

from DSL import Tensor, linear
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
