"""Run optimization passes to a fixed point."""

from __future__ import annotations

from IR_Definition.ir import Graph

from .passes import Pass


class PassManager:
    def __init__(self, passes: list[Pass] | None = None):
        self.passes: list[Pass] = list(passes) if passes else []

    def add(self, p: Pass) -> None:
        self.passes.append(p)

    def run(self, graph: Graph, max_iter: int = 10) -> bool:
        changed_any = False
        for _ in range(max_iter):
            changed = False
            for p in self.passes:
                if p.run(graph):
                    changed = True
            changed_any |= changed
            if not changed:
                break
        return changed_any


def optimize(graph: Graph, passes: list[Pass] | None = None) -> Graph:
    """Run the default pipeline in place and return the same graph.

    Keeps ``graph.inputs`` unchanged so ``reference.executor.execute``
    accepts the same feed dict before and after optimization. Only
    ``graph.nodes`` and ``graph.outputs`` are rewritten.
    """
    from .passes import (
        AlgebraicSimplification,
        CommonSubexpressionElimination,
        ConstantFolding,
        DeadCodeElimination,
    )

    manager = PassManager(
        passes
        if passes is not None
        else [
            AlgebraicSimplification(),
            CommonSubexpressionElimination(),
            ConstantFolding(),
            DeadCodeElimination(),
        ]
    )
    manager.run(graph)
    return graph
