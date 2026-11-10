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
    root_two_over_pi = np.float32(0.7978845608028654)
    cubic = np.float32(0.044715)
    one = np.float32(1.0)
    inner = root_two_over_pi * (x + cubic * x * x * x)
    return half * x * (one + np.tanh(inner))


def _run_node(node: OpNode, values: dict[str, np.ndarray]) -> None:
    if len(node.outputs) != 1:
        raise NotImplementedError("Only single-output nodes are supported.")
    try:
        args = [values[t.name] for t in node.inputs]
    except KeyError as e:
        raise ValueError(f"Node {node.op_type} has unbound input {e}.") from e
    out = node.outputs[0]
    match node.op_type:
        case OpType.CONSTANT:
            stored = node.attrs.get("value")
            if not isinstance(stored, np.ndarray):
                raise ValueError("Constant node is missing its float32 value.")
            values[out.name] = np.array(stored, dtype=F32, copy=True, order="C")
            return
        case OpType.MATMUL:
            result = _matmul(args[0], args[1])
        case OpType.BIAS_ADD | OpType.ADD:
            result = args[0] + args[1]
        case OpType.MULTIPLY:
            result = args[0] * args[1]
        case OpType.RELU:
            result = np.maximum(args[0], np.float32(0.0))
        case OpType.GELU:
            result = _gelu(args[0])
        case OpType.RESHAPE:
            result = np.reshape(args[0], out.shape)
        case _:
            raise NotImplementedError(f"No reference evaluation for {node.op_type}.")
    values[out.name] = np.array(result, dtype=F32, copy=True, order="C")


def _collect_outputs(graph: Graph, values: dict[str, np.ndarray]) -> list[np.ndarray]:
    try:
        return [values[t.name] for t in graph.outputs]
    except KeyError as e:
        raise ValueError(f"Graph output {e} was never computed.") from e


def execute(graph: Graph, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph, got {type(graph).__name__}.")
    if not graph.outputs:
        raise ValueError("Graph has no outputs; call set_outputs first.")
    values = _bind_inputs(graph, inputs)
    for node in graph.nodes:
        _run_node(node, values)
    return _collect_outputs(graph, values)
