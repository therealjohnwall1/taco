"""
Triton code generation from the Graph IR.
"""

from __future__ import annotations

from IR_Definition.ir import Graph


def walk(graph: Graph):
    return


def _sample_graph() -> Graph:
    """y = ((x @ a) @ b) + d with concrete shapes for tracing."""
    g = Graph()
    x = g.input("x", (4, 3))
    a = g.input("a", (3, 5))
    b = g.input("b", (5, 2))
    d = g.input("d", (4, 2))
    y = g.add(g.matmul(g.matmul(x, a), b), d)
    g.set_outputs([y])
    return g


if __name__ == "__main__":
    graph = _sample_graph()
    print(graph)
    print()
    print(walk(graph))
