"""Graph IR optimization passes."""

from __future__ import annotations

from IR_Definition.ir import Graph


class Pass:
    """One optimization step. Returns True when the graph changed."""

    name = "pass"

    def run(self, graph: Graph) -> bool:
        raise NotImplementedError


class DeadCodeElimination(Pass):
    """Drop nodes that do not contribute to graph outputs."""

    name = "dce"

    def run(self, graph: Graph) -> bool:
        live: set[int] = set()
        seen: set[int] = set()
        stack = list(graph.outputs)
        while stack:
            value = stack.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            producer = value.producer
            if producer is not None:
                live.add(id(producer))
                stack.extend(producer.inputs)
        before = len(graph.nodes)
        if before == 0:
            return False
        graph.nodes = [n for n in graph.nodes if id(n) in live]
        return len(graph.nodes) != before
