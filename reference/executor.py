"""NumPy reference execution for the Graph IR."""

from __future__ import annotations

import numpy as np

from IR_Definition.ir import Graph, OpNode, OpType, TensorValue

F32 = np.dtype(np.float32)


def _check_keys(graph: Graph, inputs: dict) -> None:
    expected = {t.name for t in graph.inputs}
    given = set(inputs.keys())
    if given == expected:
        return
    missing = sorted(expected - given)
    extra = sorted(given - expected)
    parts = []
    if missing:
        parts.append(f"missing inputs: {missing}")
    if extra:
        parts.append(f"unexpected inputs: {extra}")
    raise ValueError(f"Input mismatch ({'; '.join(parts)}).")


def _copy_input(want: TensorValue, arr: np.ndarray) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"Input {want.name!r} must be np.ndarray, got {type(arr).__name__}.")
    if arr.dtype != F32:
        raise ValueError(f"Input {want.name!r} must be float32, got {arr.dtype}.")
    if tuple(arr.shape) != tuple(want.shape):
        raise ValueError(f"Input {want.name!r} shape {arr.shape} != graph shape {want.shape}.")
    return np.array(arr, dtype=F32, copy=True, order="C")


def _bind_inputs(graph: Graph, inputs: dict) -> dict[str, np.ndarray]:
    if not isinstance(inputs, dict):
        raise TypeError(f"inputs must be a dict, got {type(inputs).__name__}.")
    _check_keys(graph, inputs)
    return {t.name: _copy_input(t, inputs[t.name]) for t in graph.inputs}


def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.matmul(a, b)


def _gelu(x: np.ndarray) -> np.ndarray:
    half = np.float32(0.5)
    k1 = np.float32(0.7978845608028654)
    k2 = np.float32(0.044715)
    one = np.float32(1.0)
    inner = k1 * (x + k2 * x * x * x)
    return half * x * (one + np.tanh(inner))


def _eval_node(node: OpNode, args: list[np.ndarray]) -> np.ndarray:
    match node.op_type:
        case OpType.MATMUL:
            return _matmul(args[0], args[1])
        case OpType.BIAS_ADD:
            return args[0] + args[1]
        case OpType.ADD:
            return args[0] + args[1]
        case OpType.MULTIPLY:
            return args[0] * args[1]
        case OpType.RELU:
            return np.maximum(args[0], np.float32(0.0))
        case OpType.GELU:
            return _gelu(args[0])
        case OpType.RESHAPE:
            return np.reshape(args[0], node.outputs[0].shape)
        case _:
            raise NotImplementedError(f"No reference evaluation for {node.op_type}.")


def execute(graph: Graph, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}.")
    if not graph.outputs:
        raise ValueError("Graph has no outputs; call set_outputs first.")
    values = _bind_inputs(graph, inputs)
    for node in graph.nodes:
        if len(node.outputs) != 1:
            raise NotImplementedError("Only single-output nodes are supported.")
        try:
            args = [values[t.name] for t in node.inputs]
        except KeyError as e:
            raise ValueError(f"Node {node.op_type} has unbound input {e}.") from e
        out = node.outputs[0]
        result = _eval_node(node, args)
        values[out.name] = np.array(result, dtype=F32, copy=True, order="C")
    try:
        return [values[t.name] for t in graph.outputs]
    except KeyError as e:
        raise ValueError(f"Graph output {e} was never computed.") from e
