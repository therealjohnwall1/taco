"""Run optimization passes to a fixed point."""

from __future__ import annotations

from dataclasses import dataclass

from IR_Definition.ir import Graph

from .passes import Pass


@dataclass(frozen=True)
class PassStats:
    """Observed effect of one pass invocation."""

    pass_name: str
    iteration: int
    changed: bool
    nodes_before: int
    nodes_after: int

    @property
    def nodes_removed(self) -> int:
        return self.nodes_before - self.nodes_after


class PassManager:
    def __init__(self, passes: list[Pass] | None = None):
        self.passes: list[Pass] = list(passes) if passes else []
        self.stats: list[PassStats] = []

    def add(self, p: Pass) -> None:
        self.passes.append(p)

    def run(self, graph: Graph, max_iter: int = 10) -> bool:
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        changed_any = False
        self.stats.clear()
        for iteration in range(max_iter):
            changed = False
            for p in self.passes:
                before = len(graph.nodes)
                pass_changed = p.run(graph)
                self.stats.append(
                    PassStats(p.name, iteration, pass_changed, before, len(graph.nodes))
                )
                changed |= pass_changed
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
