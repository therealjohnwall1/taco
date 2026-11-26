from diagnostics import estimate_node_stats, format_stats_table
from IR_Definition.ir import Graph


def test_matmul_stats_estimate_flops_bytes_and_intensity():
    graph = Graph()
    a = graph.input("A", (8, 4))
    b = graph.input("B", (4, 6))
    out = graph.matmul(a, b)
    graph.set_outputs([out])
    row = estimate_node_stats(graph)[0]
    assert row.flops == 2 * 8 * 6 * 4
    assert row.bytes_moved == (8 * 4 + 4 * 6 + 8 * 6) * 4
    assert row.arithmetic_intensity > 0


def test_stats_table_includes_node_rows():
    graph = Graph()
    a = graph.input("A", (2, 2))
    b = graph.input("B", (2, 2))
    graph.set_outputs([graph.relu(graph.matmul(a, b))])
    table = format_stats_table(graph)
    assert "flops/byte" in table
    assert "matmul" in table
    assert "relu" in table
