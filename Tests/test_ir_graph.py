"""Graph IR tests: construction, shape rules, dtype/device rules, printing."""

import pytest

from IR_Definition.ir import Device, Graph, OpType, Storage, TensorValue


def _basic_graph():
    g = Graph()
    a = g.input("A", (2, 3), device=Device.CUDA)
    b = g.input("B", (3, 4), device=Device.CUDA)
    return g, a, b


def test_graph_inputs_can_be_created():
    g = Graph()
    a = g.input("A", (128, 256), device=Device.CUDA)
    assert a.name == "A"
    assert a.shape == (128, 256)
    assert a.dtype == "float32"
    assert a.storage is not None
    assert a.storage.device == Device.CUDA
    assert a.producer is None
    assert a in g.inputs


def test_valid_matmul():
    g, a, b = _basic_graph()
    c = g.matmul(a, b)
    assert c.shape == (2, 4)
    assert c.dtype == "float32"


def test_invalid_matmul_inner_dimensions():
    g = Graph()
    a = g.input("A", (2, 3))
    b = g.input("B", (5, 4))
    with pytest.raises(ValueError):
        g.matmul(a, b)


def test_matmul_rejects_non_rank2():
    g = Graph()
    a = g.input("A", (2, 3, 4))
    b = g.input("B", (3, 4))
    with pytest.raises(ValueError):
        g.matmul(a, b)
    g2 = Graph()
    c = g2.input("C", (4,))
    d = g2.input("D", (4, 5))
    with pytest.raises(ValueError):
        g2.matmul(c, d)


def test_valid_bias_add():
    g = Graph()
    m = g.input("M", (8, 16))
    b = g.input("b", (16,))
    out = g.bias_add(m, b)
    assert out.shape == (8, 16)


def test_invalid_bias_add_shape():
    g = Graph()
    m = g.input("M", (8, 16))
    b = g.input("b", (8,))
    with pytest.raises(ValueError):
        g.bias_add(m, b)


def test_valid_add_identical_shapes():
    g = Graph()
    x = g.input("X", (4, 8))
    y = g.input("Y", (4, 8))
    out = g.add(x, y)
    assert out.shape == (4, 8)


def test_add_rejects_different_shapes():
    g = Graph()
    x = g.input("X", (4, 8))
    y = g.input("Y", (4, 4))
    with pytest.raises(ValueError):
        g.add(x, y)


def test_valid_multiply_identical_shapes():
    g = Graph()
    x = g.input("X", (4, 8))
    y = g.input("Y", (4, 8))
    out = g.multiply(x, y)
    assert out.shape == (4, 8)


def test_multiply_rejects_different_shapes():
    g = Graph()
    x = g.input("X", (4, 8))
    y = g.input("Y", (8, 4))
    with pytest.raises(ValueError):
        g.multiply(x, y)


def test_relu_preserves_shape():
    g = Graph()
    x = g.input("X", (5, 7))
    out = g.relu(x)
    assert out.shape == (5, 7)
    # Any rank works.
    y = g.input("Y", (2, 3, 4))
    assert g.relu(y).shape == (2, 3, 4)


def test_gelu_preserves_shape():
    g = Graph()
    x = g.input("X", (5, 7))
    out = g.gelu(x)
    assert out.shape == (5, 7)


def test_valid_reshape():
    g = Graph()
    a = g.input("A", (2, 6))
    b = g.reshape(a, (3, 4))
    assert b.shape == (3, 4)


def test_reshape_preserves_same_storage():
    g = Graph()
    a = g.input("A", (2, 6))
    b = g.reshape(a, (3, 4))
    assert b.storage is a.storage


def test_invalid_reshape_element_count():
    g = Graph()
    a = g.input("A", (2, 6))
    with pytest.raises(ValueError):
        g.reshape(a, (5, 3))


def test_unsupported_dtype_raises():
    g = Graph()
    with pytest.raises(ValueError):
        g.input("A", (2, 3), dtype="float64")
    # Operations must also reject non-float32 tensors.
    g2 = Graph()
    sa = Storage("sa", Device.CUDA)
    sb = Storage("sb", Device.CUDA)
    a = TensorValue("A", (2, 3), dtype="float64", storage=sa)
    b = TensorValue("B", (3, 4), dtype="float32", storage=sb)
    with pytest.raises(ValueError):
        g2.matmul(a, b)


def test_binary_ops_reject_different_devices():
    g = Graph()
    host = g.input("H", (2, 3), device=Device.HOST)
    cuda = g.input("C", (3, 4), device=Device.CUDA)
    with pytest.raises(ValueError):
        g.matmul(host, cuda)

    g2 = Graph()
    x = g2.input("X", (4, 4), device=Device.HOST)
    y = g2.input("Y", (4, 4), device=Device.CUDA)
    with pytest.raises(ValueError):
        g2.add(x, y)
    with pytest.raises(ValueError):
        g2.multiply(x, y)

    g3 = Graph()
    m = g3.input("M", (4, 4), device=Device.HOST)
    bb = g3.input("b", (4,), device=Device.CUDA)
    with pytest.raises(ValueError):
        g3.bias_add(m, bb)


def test_producer_relationships_are_correct():
    g, a, b = _basic_graph()
    c = g.matmul(a, b)
    assert c.producer is g.nodes[0]
    assert g.nodes[0].op_type == OpType.MATMUL
    assert a.producer is None


def test_graph_node_order_matches_construction_order():
    g = Graph()
    a = g.input("A", (128, 256))
    b = g.input("B", (256, 512))
    bias = g.input("b", (512,))
    c = g.matmul(a, b)
    d = g.bias_add(c, bias)
    y = g.relu(d)
    assert [n.op_type for n in g.nodes] == [
        OpType.MATMUL,
        OpType.BIAS_ADD,
        OpType.RELU,
    ]
    assert c.shape == (128, 512)
    assert d.shape == (128, 512)
    assert y.shape == (128, 512)


def test_graph_outputs_can_be_assigned():
    g, a, b = _basic_graph()
    c = g.matmul(a, b)
    g.set_outputs([c])
    assert g.outputs == [c]
    with pytest.raises(TypeError):
        g.set_outputs(["not-a-tensor"])  # type: ignore[list-item]


def test_string_representation_includes_ops_and_shapes():
    g = Graph()
    a = g.input("A", (128, 256), device=Device.CUDA)
    b = g.input("B", (256, 512), device=Device.CUDA)
    bias = g.input("b", (512,), device=Device.CUDA)
    c = g.matmul(a, b)
    d = g.bias_add(c, bias)
    y = g.relu(d)
    g.set_outputs([y])
    s = str(g)
    assert "MatMul" in s
    assert "BiasAdd" in s
    assert "ReLU" in s
    assert "128" in s
    assert "512" in s
    assert "float32" in s
    assert "return" in s
    # Input names and relationships are visible.
    assert "A" in s and "B" in s


def test_graph_repr_summarizes_structure():
    graph = Graph()
    a = graph.input("A", (2, 3))
    b = graph.input("B", (3, 4))
    out = graph.matmul(a, b)
    graph.set_outputs([out])
    assert repr(graph) == "Graph(inputs=2, nodes=1, outputs=1)"


def test_count_ops_summarizes_node_types():
    graph = Graph()
    a = graph.input("A", (2, 3))
    b = graph.input("B", (3, 4))
    bias = graph.input("bias", (4,))
    out = graph.relu(graph.bias_add(graph.matmul(a, b), bias))
    graph.set_outputs([out])
    assert graph.count_ops() == {"matmul": 1, "bias_add": 1, "relu": 1}
