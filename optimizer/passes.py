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
            try:
                folded = _fold_op(node.op_type, consts, tuple(node.outputs[0].shape))  # type: ignore[arg-type]
            except NotImplementedError:
                continue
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


_COMMUTATIVE = (OpType.ADD, OpType.MULTIPLY)


def _cse_key(node, inputs: list[TensorValue]):
    if node.op_type == OpType.CONSTANT:
        value = node.attrs.get("value")
        blob = value.tobytes() if isinstance(value, np.ndarray) else repr(value)
        out = node.outputs[0]
        return (OpType.CONSTANT, tuple(out.shape), out.dtype, blob)
    if len(node.outputs) != 1:
        return None
    if node.op_type in _COMMUTATIVE:
        in_key = tuple(sorted(id(t) for t in inputs))
    else:
        in_key = tuple(id(t) for t in inputs)
    if node.op_type == OpType.RESHAPE:
        attrs_key = (tuple(node.attrs.get("shape", ())),)
    elif not node.attrs:
        attrs_key = ()
    else:
        attrs_key = tuple(sorted((k, repr(v)) for k, v in node.attrs.items()))
    out = node.outputs[0]
    return (node.op_type, in_key, attrs_key, tuple(out.shape), out.dtype)


class AlgebraicSimplification(Pass):
    """Remove simple algebraic identities such as x + 0 and x * 1."""

    name = "algebraic-simplify"

    def run(self, graph: Graph) -> bool:
        replacements: dict[int, TensorValue] = {}
        new_nodes = []
        changed = False
        for node in graph.nodes:
            if len(node.inputs) != 2 or len(node.outputs) != 1:
                new_nodes.append(node)
                continue
            inputs = [replacements.get(id(t), t) for t in node.inputs]
            if any(new is not old for new, old in zip(inputs, node.inputs)):
                node.inputs = inputs
                changed = True
            left, right = inputs
            left_const = _const_value(left)
            right_const = _const_value(right)
            replacement = None
            if node.op_type in (OpType.ADD, OpType.BIAS_ADD):
                if left_const is not None and not np.any(left_const):
                    replacement = right
                elif right_const is not None and not np.any(right_const):
                    replacement = left
            elif node.op_type == OpType.MULTIPLY:
                if left_const is not None and np.all(left_const == np.float32(1.0)):
                    replacement = right
                elif right_const is not None and np.all(right_const == np.float32(1.0)):
                    replacement = left
            if replacement is None:
                new_nodes.append(node)
            else:
                replacements[id(node.outputs[0])] = replacement
                changed = True
        new_outputs = [replacements.get(id(t), t) for t in graph.outputs]
        if any(new is not old for new, old in zip(new_outputs, graph.outputs)):
            graph.outputs = new_outputs
            changed = True
        graph.nodes = new_nodes
        return changed


class CommonSubexpressionElimination(Pass):
    """Reuse the first computation when an identical op reappears."""

    name = "cse"

    def run(self, graph: Graph) -> bool:
        if not graph.nodes:
            return False
        canonical: dict[int, TensorValue] = {}
        seen: dict = {}
        new_nodes = []
        changed = False
        for node in graph.nodes:
            if len(node.outputs) != 1:
                new_nodes.append(node)
                continue
            rewritten = [canonical.get(id(t), t) for t in node.inputs]
            if any(n is not o for n, o in zip(rewritten, node.inputs)):
                node.inputs = rewritten
                changed = True
            key = _cse_key(node, rewritten)
            if key is None:
                new_nodes.append(node)
                canonical[id(node.outputs[0])] = node.outputs[0]
                continue
            if key in seen:
                canonical[id(node.outputs[0])] = seen[key]
                changed = True
                continue
            seen[key] = node.outputs[0]
            canonical[id(node.outputs[0])] = node.outputs[0]
            new_nodes.append(node)
        new_outputs = [canonical.get(id(t), t) for t in graph.outputs]
        if any(n is not o for n, o in zip(new_outputs, graph.outputs)):
            graph.outputs = new_outputs
            changed = True
        if len(new_nodes) != len(graph.nodes):
            changed = True
        graph.nodes = new_nodes
        return changed
