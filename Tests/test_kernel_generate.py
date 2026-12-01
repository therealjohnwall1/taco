"""KernelGenerate tests: per-op expressions and whole-graph Triton source."""

import ast

import numpy as np
import pytest

from DSL import Tensor, gelu, relu
from IR_Definition.ir import Graph, OpType
from IR_generator import lower_to_ir
from KernelGenerate.generate import _sample_graph, emit, generate, walk


def _t(shape):
    return Tensor(np.zeros(shape, dtype=np.float32))


_EMIT_CASES = [
    (OpType.MATMUL, lambda: _t((2, 3)) @ _t((3, 4)), "tl.dot("),
    (OpType.BIAS_ADD, lambda: _t((2, 3)) @ _t((3, 4)) + _t((4,)), "tl.expand_dims("),
    (OpType.ADD, lambda: _t((2, 3)) + _t((2, 3)), " + "),
    (OpType.MULTIPLY, lambda: _t((2, 3)) * _t((2, 3)), " * "),
    (OpType.RELU, lambda: relu(_t((2, 3))), "tl.maximum("),
    (OpType.GELU, lambda: gelu(_t((2, 3))), "tl.sigmoid("),
]


@pytest.mark.parametrize(("op_type", "build", "snippet"), _EMIT_CASES)
def test_emit_expression_per_op(op_type, build, snippet):
    graph = lower_to_ir(build())
    node = next(n for n in graph.nodes if n.op_type == op_type)
    values = {
        t.name: f"arg_{t.name}"
        for t in graph.inputs + [o for n in graph.nodes for o in n.outputs]
    }

    expr = emit(node, values)

    assert snippet in expr
    for t in node.inputs:
        assert values[t.name] in expr


def test_emit_keeps_matmul_operand_order():
    graph = lower_to_ir(_t((2, 3)) @ _t((3, 4)))
    node = graph.nodes[0]
    assert emit(node, {"input0": "LHS", "input1": "RHS"}) == (
        'tl.dot(LHS, RHS, input_precision="ieee")'
    )


def test_emit_reshape_is_a_view():
    graph = Graph()
    a = graph.input("a", (2, 6))
    graph.reshape(a, (3, 4))
    assert emit(graph.nodes[0], {"a": "view"}) == "view"


def test_emit_unknown_op_raises():
    graph = lower_to_ir(_t((2, 3)) @ _t((3, 4)))
    node = graph.nodes[0]
    node.op_type = "not_an_op"
    with pytest.raises(NotImplementedError):
        emit(node, {"input0": "A", "input1": "B"})


def test_walk_loads_emits_and_stores_in_order():
    lines = walk(_sample_graph())

    assert len(lines) == 4 + 3 + 1  # loads + node assignments + store
    assert [line.split(" = ")[0] for line in lines[:4]] == ["in0", "in1", "in2", "in3"]
    assert all(line.startswith(f"in{i} = tl.load(") for i, line in enumerate(lines[:4]))
    assert lines[4].startswith("v0 = tl.dot(")
    assert lines[5].startswith("v1 = tl.dot(")
    assert lines[6] == "v2 = v1 + in3"
    assert lines[7].startswith("tl.store(")


def test_walk_pads_blocks_and_masks_tails():
    graph = Graph()
    x = graph.input("x", (20, 3))
    graph.set_outputs([graph.relu(x)])

    load = walk(graph)[0]

    assert "tl.arange(0, 32)" in load  # 20 rounds up to 32
    assert "< 20" in load and "< 3" in load
    assert "other=0.0" in load


def test_walk_vector_is_one_dimensional():
    graph = Graph()
    x = graph.input("x", (5,))
    graph.set_outputs([graph.relu(x)])

    load, _, store = walk(graph)

    assert "[:, None]" not in load
    assert "tl.arange(0, 16), mask=tl.arange(0, 16) < 5" in load
    assert "mask=tl.arange(0, 16) < 5" in store


def test_generate_signature_and_syntax():
    src = generate(_sample_graph())
    tree = ast.parse(src)  # also proves the emitted module is valid Python

    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    assert fn.name == "fused_kernel"
    assert [a.arg for a in fn.args.args] == [
        "x_ptr", "a_ptr", "b_ptr", "d_ptr", "_2_ptr",
    ]
    assert "@triton.jit" in src
    assert src.count("tl.store(") == 1


def test_generate_multiple_outputs():
    a, b = _t((2, 3)), _t((2, 3))
    graph = lower_to_ir([a + b, a * b])
    src = generate(graph)
    tree = ast.parse(src)

    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    assert len(fn.args.args) == 4  # 2 inputs + 2 outputs, no duplicates
    assert src.count("tl.store(") == 2


def test_generate_graph_whose_output_is_an_input():
    graph = Graph()
    x = graph.input("x", (4,))
    graph.set_outputs([x])

    src = generate(graph)
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef))

    assert [a.arg for a in fn.args.args] == ["x_ptr"]
    assert src.count("x_ptr") == 3  # signature + load + store
