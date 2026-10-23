from IR_Definition.ir import Graph



def test_topological_sort_orders_diamond_dependencies():
    g = Graph()
    x = g.input("x", (2, 2))
    left = g.relu(x)
    right = g.gelu(x)
    joined = g.add(left, right)
    g.set_outputs([joined])
    ordered = g.topological_sort()
    positions = {id(node): i for i, node in enumerate(ordered)}
    assert positions[id(left.producer)] < positions[id(joined.producer)]
    assert positions[id(right.producer)] < positions[id(joined.producer)]


def test_validate_acyclic_detects_mutated_cycle():
    g = Graph()
    x = g.input("x", (2, 2))
    y = g.relu(x)
    z = g.relu(y)
    z.producer.inputs[0] = z
    try:
        g.validate_acyclic()
    except ValueError as exc:
        assert "cyclic" in str(exc)
    else:
        raise AssertionError("expected cycle detection")


def test_graph_serialization_to_dict_representation():
    g = Graph()
    x = g.input("x", (2, 2))
    y = g.relu(x)
    g.set_outputs([y])
    data = g.to_dict()
    assert data["inputs"][0]["name"] == "x"
    assert data["inputs"][0]["shape"] == [2, 2]
    assert data["nodes"][0]["op_type"] == "relu"
    assert data["nodes"][0]["inputs"] == ["x"]
    assert data["outputs"] == [y.name]
