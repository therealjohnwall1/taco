"""Graph IR optimization passes."""

from __future__ import annotations

import numpy as np

from IR_Definition.ir import Graph, OpType, TensorValue


class Pass:
    """One optimization step. Returns True when the graph changed."""

    name = "pass"

    def run(self, graph: Graph) -> bool:
        raise NotImplementedError


def _const_value(t: TensorValue) -> np.ndarray | None:
    producer = t.producer
    if producer is None or producer.op_type != OpType.CONSTANT:
        return None
    value = producer.attrs.get("value")
    return value if isinstance(value, np.ndarray) else None


def _fold_op(node_op: OpType, args: list[np.ndarray], shape: tuple[int, ...]):
    if node_op == OpType.MATMUL:
        result = np.matmul(args[0], args[1])
    elif node_op in (OpType.BIAS_ADD, OpType.ADD):
        result = args[0] + args[1]
    elif node_op == OpType.MULTIPLY:
        result = args[0] * args[1]
    elif node_op == OpType.RELU:
        result = np.maximum(args[0], np.float32(0.0))
    elif node_op == OpType.GELU:
        half = np.float32(0.5)
        root = np.float32(0.7978845608028654)
        cubic = np.float32(0.044715)
        one = np.float32(1.0)
        inner = root * (args[0] + cubic * args[0] * args[0] * args[0])
        result = half * args[0] * (one + np.tanh(inner))
    elif node_op == OpType.RESHAPE:
        result = np.reshape(args[0], shape)
    else:
        raise NotImplementedError(f"Cannot fold {node_op}.")
    folded = np.array(result, dtype=np.float32, copy=True, order="C")
    folded.setflags(write=False)
    return folded


class ConstantFolding(Pass):
    """Evaluate ops whose inputs are all constants."""

    name = "const-fold"

    def run(self, graph: Graph) -> bool:
        changed = False
        for node in graph.nodes:
            if node.op_type == OpType.CONSTANT:
                continue
            consts = [_const_value(t) for t in node.inputs]
            if not consts or any(v is None for v in consts):
                continue
            folded = _fold_op(node.op_type, consts, tuple(node.outputs[0].shape))  # type: ignore[arg-type]
            if tuple(folded.shape) != tuple(node.outputs[0].shape):
                continue
            node.inputs = []
            node.attrs = {"value": folded}
            node.op_type = OpType.CONSTANT
            changed = True
        return changed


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
