"""Graph IR for the GPU matrix-computation compiler.

Pipeline stage: Python DSL -> Graph IR -> shape/type analysis -> (later: fusion, tiling, Triton).

The Graph IR represents operations lazily as a DAG instead of executing them.
This module only builds and validates the graph; it performs no computation,
no real memory allocation, and no code generation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np

from IR_Definition.validation import DTypeError, ShapeMismatchError


class Device(Enum):
    """Logical device where a tensor lives. Metadata only."""

    HOST = "host"
    CUDA = "cuda"


class OpType(Enum):
    """Supported operations in the Graph IR."""

    MATMUL = "matmul"
    BIAS_ADD = "bias_add"
    ADD = "add"
    MULTIPLY = "multiply"
    RELU = "relu"
    GELU = "gelu"
    RESHAPE = "reshape"
    CONSTANT = "constant"


#: Human-readable names used when printing the IR.
_OP_DISPLAY: dict[OpType, str] = {
    OpType.MATMUL: "MatMul",
    OpType.BIAS_ADD: "BiasAdd",
    OpType.ADD: "Add",
    OpType.MULTIPLY: "Multiply",
    OpType.RELU: "ReLU",
    OpType.GELU: "GELU",
    OpType.RESHAPE: "Reshape",
    OpType.CONSTANT: "Constant",
}

_SUPPORTED_DTYPE = "float32"


@dataclass
class Storage:
    """Logical memory backing a tensor. Metadata only, no allocation."""

    name: str
    device: Device


@dataclass
class TensorValue:
    """A logical tensor in the computation graph."""

    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"
    storage: Optional[Storage] = None
    producer: Optional["OpNode"] = None


@dataclass
class OpNode:
    """One operation in the graph."""

    op_type: OpType
    inputs: list[TensorValue]
    outputs: list[TensorValue]
    attrs: dict[str, Any] = field(default_factory=dict)


def _validate_dtype(dtype: str) -> str:
    """Only float32 is supported; raise instead of converting."""
    if dtype != _SUPPORTED_DTYPE:
        raise DTypeError(
            f"Unsupported dtype {dtype!r}: only 'float32' is supported."
        )
    return dtype


def _validate_shape(shape: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Validate logical shape and normalize it to tuple[int, ...]."""
    if isinstance(shape, list):
        shape = tuple(shape)
    if not isinstance(shape, tuple):
        raise ValueError(
            f"Shape must be tuple[int, ...], got {type(shape).__name__}: {shape!r}."
        )
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise ShapeMismatchError(
                f"Shape dimensions must be positive integers, got {shape!r}."
            )
        if dim <= 0:
            raise ShapeMismatchError(
                f"Shape dimensions must be positive integers, got {shape!r}."
            )
    return shape


def _numel(shape: tuple[int, ...]) -> int:
    """Total element count. Empty shape () is a scalar with 1 element."""
    if len(shape) == 0:
        return 1
    return math.prod(shape)


def _normalize_device(device: Device | str) -> Device:
    if isinstance(device, Device):
        return device
    if isinstance(device, str):
        lowered = device.lower()
        if lowered == "host":
            return Device.HOST
        if lowered == "cuda":
            return Device.CUDA
        raise ValueError(
            f"Unsupported device {device!r}: expected Device.HOST or Device.CUDA."
        )
    raise TypeError(f"Device must be Device or str, got {type(device).__name__}.")


def _require_tensor(value: Any, what: str) -> TensorValue:
    if not isinstance(value, TensorValue):
        raise TypeError(f"{what} must be a TensorValue, got {type(value).__name__}.")
    return value


def _require_same_device(tensors: list[TensorValue], op_name: str) -> None:
    """Reject compute across host and cuda when device metadata exists."""
    devices = {
        t.storage.device for t in tensors if t.storage is not None
    }
    if len(devices) > 1:
        desc = ", ".join(
            f"{t.name}@{t.storage.device.value}"
            for t in tensors
            if t.storage is not None
        )
        raise ValueError(f"{op_name} requires tensors on the same device, got: {desc}.")


def _resolve_device(tensors: list[TensorValue]) -> Device:
    """Pick the device for a fresh compute result."""
    for t in tensors:
        if t.storage is not None:
            return t.storage.device
    return Device.CUDA


def _fmt_name(name: str) -> str:
    return name if name.startswith("%") else f"%{name}"


def _fmt_tensor_type(t: TensorValue) -> str:
    shape_str = ",".join(str(d) for d in t.shape)
    return f"{t.dtype}[{shape_str}]"


@dataclass
class Graph:
    """Owns the computation: inputs, op nodes in construction order, outputs."""

    inputs: list[TensorValue] = field(default_factory=list)
    nodes: list[OpNode] = field(default_factory=list)
    outputs: list[TensorValue] = field(default_factory=list)
    _next_id: int = field(default=0, repr=False, compare=False)
    _next_storage_id: int = field(default=0, repr=False, compare=False)

    # -- internal helpers -------------------------------------------------

    def _used_value_names(self) -> set[str]:
        names = {t.name for t in self.inputs}
        for node in self.nodes:
            for t in node.inputs + node.outputs:
                names.add(t.name)
        for t in self.outputs:
            names.add(t.name)
        return names

    def _fresh_value_name(self) -> str:
        used = self._used_value_names()
        while True:
            name = f"%{self._next_id}"
            self._next_id += 1
            if name not in used:
                return name

    def _fresh_storage(self, device: Device) -> Storage:
        used = {t.storage.name for t in self._all_tensors() if t.storage is not None}
        while True:
            name = f"s{self._next_storage_id}"
            self._next_storage_id += 1
            if name not in used:
                return Storage(name=name, device=device)

    def _all_tensors(self) -> list[TensorValue]:
        tensors: list[TensorValue] = list(self.inputs)
        for node in self.nodes:
            tensors.extend(node.outputs)
        return tensors

    def _append_node(
        self,
        op_type: OpType,
        inputs: list[TensorValue],
        output_shape: tuple[int, ...],
        output_dtype: str,
        output_storage: Storage,
        attrs: Optional[dict[str, Any]] = None,
    ) -> TensorValue:
        """Create output value + node, link producer, append, return value."""
        out = TensorValue(
            name=self._fresh_value_name(),
            shape=output_shape,
            dtype=output_dtype,
            storage=output_storage,
            producer=None,
        )
        node = OpNode(
            op_type=op_type,
            inputs=list(inputs),
            outputs=[out],
            attrs=dict(attrs) if attrs else {},
        )
        out.producer = node
        self.nodes.append(node)
        return out

    # -- graph inputs -----------------------------------------------------

    def input(
        self,
        name: str,
        shape: tuple[int, ...],
        device: Device | str = Device.CUDA,
        dtype: str = "float32",
    ) -> TensorValue:
        """Create a graph input (no OpNode, producer=None)."""
        if not isinstance(name, str) or not name:
            raise ValueError(f"Input name must be a non-empty string, got {name!r}.")
        if name in self._used_value_names():
            raise ValueError(f"Duplicate tensor name {name!r} in graph.")
        _validate_dtype(dtype)
        clean_shape = _validate_shape(shape)
        clean_device = _normalize_device(device)
        storage = Storage(name=f"{name}_storage", device=clean_device)
        tensor = TensorValue(
            name=name,
            shape=clean_shape,
            dtype=dtype,
            storage=storage,
            producer=None,
        )
        self.inputs.append(tensor)
        return tensor

    def constant(
        self,
        value: np.ndarray,
        device: Device | str = Device.CUDA,
        name: Optional[str] = None,
    ) -> TensorValue:
        """Create a constant tensor backed by an immutable float32 buffer."""
        if not isinstance(value, np.ndarray):
            raise TypeError(
                f"Constant value must be np.ndarray, got {type(value).__name__}."
            )
        if value.dtype != np.dtype(np.float32):
            raise ValueError(
                f"Constant value must be float32, got {value.dtype}."
            )
        buf = np.array(value, dtype=np.float32, copy=True, order="C")
        buf.setflags(write=False)
        clean_shape = _validate_shape(tuple(buf.shape))
        clean_device = _normalize_device(device)
        if name is None:
            tensor_name = self._fresh_value_name()
        else:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"Constant name must be a non-empty string, got {name!r}."
                )
            if name in self._used_value_names():
                raise ValueError(f"Duplicate tensor name {name!r} in graph.")
            tensor_name = name
        out = TensorValue(
            name=tensor_name,
            shape=clean_shape,
            dtype="float32",
            storage=self._fresh_storage(clean_device),
            producer=None,
        )
        node = OpNode(
            op_type=OpType.CONSTANT,
            inputs=[],
            outputs=[out],
            attrs={"value": buf},
        )
        out.producer = node
        self.nodes.append(node)
        return out

    # -- binary / unary ops -----------------------------------------------

    def matmul(self, a: TensorValue, b: TensorValue) -> TensorValue:
        """Rank-2 only: (M, K) @ (K, N) -> (M, N)."""
        _require_tensor(a, "matmul lhs")
        _require_tensor(b, "matmul rhs")
        _validate_dtype(a.dtype)
        _validate_dtype(b.dtype)
        if len(a.shape) != 2 or len(b.shape) != 2:
            raise ShapeMismatchError(
                f"MatMul requires rank-2 operands, got {a.shape} and {b.shape}."
            )
        if a.shape[1] != b.shape[0]:
            raise ShapeMismatchError(
                f"MatMul inner dimensions mismatch: {a.shape} @ {b.shape} "
                f"(K={a.shape[1]} != {b.shape[0]})."
            )
        _require_same_device([a, b], "MatMul")
        device = _resolve_device([a, b])
        out_shape = (a.shape[0], b.shape[1])
        return self._append_node(
            OpType.MATMUL, [a, b], out_shape, "float32",
            self._fresh_storage(device),
        )

    def bias_add(self, matrix: TensorValue, bias: TensorValue) -> TensorValue:
        """Epilogue case: (M, N) + (N,) -> (M, N)."""
        _require_tensor(matrix, "bias_add matrix")
        _require_tensor(bias, "bias_add bias")
        _validate_dtype(matrix.dtype)
        _validate_dtype(bias.dtype)
        if len(matrix.shape) != 2:
            raise ShapeMismatchError(
                f"BiasAdd requires a rank-2 matrix, got {matrix.shape}."
            )
        if len(bias.shape) != 1:
            raise ShapeMismatchError(
                f"BiasAdd requires a rank-1 bias, got {bias.shape}."
            )
        if bias.shape[0] != matrix.shape[1]:
            raise ShapeMismatchError(
                f"BiasAdd shape mismatch: matrix {matrix.shape} with bias {bias.shape} "
                f"(expected bias dim {matrix.shape[1]})."
            )
        _require_same_device([matrix, bias], "BiasAdd")
        device = _resolve_device([matrix, bias])
        return self._append_node(
            OpType.BIAS_ADD, [matrix, bias], tuple(matrix.shape), "float32",
            self._fresh_storage(device),
        )

    def add(self, x: TensorValue, y: TensorValue) -> TensorValue:
        """Elementwise add; shapes must match exactly (no broadcasting yet)."""
        _require_tensor(x, "add lhs")
        _require_tensor(y, "add rhs")
        _validate_dtype(x.dtype)
        _validate_dtype(y.dtype)
        if tuple(x.shape) != tuple(y.shape):
            raise ShapeMismatchError(
                f"Add requires identical shapes, got {x.shape} and {y.shape}."
            )
        _require_same_device([x, y], "Add")
        device = _resolve_device([x, y])
        return self._append_node(
            OpType.ADD, [x, y], tuple(x.shape), "float32",
            self._fresh_storage(device),
        )

    def multiply(self, x: TensorValue, y: TensorValue) -> TensorValue:
        """Elementwise multiply; shapes must match exactly."""
        _require_tensor(x, "multiply lhs")
        _require_tensor(y, "multiply rhs")
        _validate_dtype(x.dtype)
        _validate_dtype(y.dtype)
        if tuple(x.shape) != tuple(y.shape):
            raise ShapeMismatchError(
                f"Multiply requires identical shapes, got {x.shape} and {y.shape}."
            )
        _require_same_device([x, y], "Multiply")
        device = _resolve_device([x, y])
        return self._append_node(
            OpType.MULTIPLY, [x, y], tuple(x.shape), "float32",
            self._fresh_storage(device),
        )

    def relu(self, x: TensorValue) -> TensorValue:
        """Elementwise ReLU; preserves shape for any rank."""
        _require_tensor(x, "relu input")
        _validate_dtype(x.dtype)
        device = _resolve_device([x])
        return self._append_node(
            OpType.RELU, [x], tuple(x.shape), "float32",
            self._fresh_storage(device),
        )

    def gelu(self, x: TensorValue) -> TensorValue:
        """Elementwise GELU; preserves shape for any rank."""
        _require_tensor(x, "gelu input")
        _validate_dtype(x.dtype)
        device = _resolve_device([x])
        return self._append_node(
            OpType.GELU, [x], tuple(x.shape), "float32",
            self._fresh_storage(device),
        )

    def reshape(
        self, x: TensorValue, new_shape: tuple[int, ...]
    ) -> TensorValue:
        """Logical reshape/view; total elements must match, storage is reused."""
        _require_tensor(x, "reshape input")
        _validate_dtype(x.dtype)
        clean = _validate_shape(new_shape)
        if _numel(tuple(x.shape)) != _numel(clean):
            raise ShapeMismatchError(
                f"Reshape element count mismatch: {tuple(x.shape)} "
                f"({_numel(tuple(x.shape))} elements) cannot become "
                f"{clean} ({_numel(clean)} elements)."
            )
        if x.storage is None:
            raise ValueError("Reshape requires an input with Storage metadata.")
        out = TensorValue(
            name=self._fresh_value_name(),
            shape=clean,
            dtype=x.dtype,
            storage=x.storage,  # SAME object, no new allocation.
            producer=None,
        )
        node = OpNode(
            op_type=OpType.RESHAPE,
            inputs=[x],
            outputs=[out],
            attrs={"shape": clean},
        )
        out.producer = node
        self.nodes.append(node)
        return out

    def view(self, x: TensorValue, new_shape: tuple[int, ...]) -> TensorValue:
        """Alias for reshape (view shares the same Storage object)."""
        return self.reshape(x, new_shape)


    def count_ops(self) -> dict[str, int]:
        """Count graph nodes by operation type for diagnostics."""
        counts: dict[str, int] = {}
        for node in self.nodes:
            key = node.op_type.value
            counts[key] = counts.get(key, 0) + 1
        return counts



    def to_dict(self) -> dict[str, Any]:
        """Serialize graph structure and shapes to a JSON-compatible dictionary."""
        def tensor_data(t: TensorValue) -> dict[str, Any]:
            return {
                "name": t.name,
                "shape": list(t.shape),
                "dtype": t.dtype,
                "device": None if t.storage is None else t.storage.device.value,
            }

        def attr_data(value: Any) -> Any:
            if isinstance(value, np.ndarray):
                return {"shape": list(value.shape), "dtype": str(value.dtype), "value": value.tolist()}
            if isinstance(value, tuple):
                return list(value)
            return value

        return {
            "inputs": [tensor_data(t) for t in self.inputs],
            "nodes": [
                {
                    "op_type": node.op_type.value,
                    "inputs": [t.name for t in node.inputs],
                    "outputs": [tensor_data(t) for t in node.outputs],
                    "attrs": {key: attr_data(value) for key, value in node.attrs.items()},
                }
                for node in self.nodes
            ],
            "outputs": [t.name for t in self.outputs],
        }


    def clone(self) -> "Graph":
        """Deep-copy graph connectivity so optimization need not mutate the original."""
        cloned = Graph()
        values: dict[int, TensorValue] = {}
        for tensor in self.inputs:
            assert tensor.storage is not None
            values[id(tensor)] = cloned.input(
                tensor.name,
                tuple(tensor.shape),
                device=tensor.storage.device,
                dtype=tensor.dtype,
            )
        for node in self.topological_sort():
            inputs = [values[id(t)] for t in node.inputs]
            if node.op_type == OpType.CONSTANT:
                values[id(node.outputs[0])] = cloned.constant(
                    np.array(node.attrs["value"], dtype=np.float32, copy=True),
                    device=node.outputs[0].storage.device if node.outputs[0].storage else Device.CUDA,
                    name=node.outputs[0].name,
                )
            elif node.op_type == OpType.MATMUL:
                values[id(node.outputs[0])] = cloned.matmul(inputs[0], inputs[1])
            elif node.op_type == OpType.BIAS_ADD:
                values[id(node.outputs[0])] = cloned.bias_add(inputs[0], inputs[1])
            elif node.op_type == OpType.ADD:
                values[id(node.outputs[0])] = cloned.add(inputs[0], inputs[1])
            elif node.op_type == OpType.MULTIPLY:
                values[id(node.outputs[0])] = cloned.multiply(inputs[0], inputs[1])
            elif node.op_type == OpType.RELU:
                values[id(node.outputs[0])] = cloned.relu(inputs[0])
            elif node.op_type == OpType.GELU:
                values[id(node.outputs[0])] = cloned.gelu(inputs[0])
            elif node.op_type == OpType.RESHAPE:
                values[id(node.outputs[0])] = cloned.reshape(inputs[0], tuple(node.attrs["shape"]))
            else:
                raise ValueError(f"Cannot clone unsupported op {node.op_type.value}.")
        cloned.set_outputs([values[id(t)] for t in self.outputs])
        return cloned

    def topological_sort(self) -> list[OpNode]:
        """Return nodes in dependency order and reject malformed cyclic graphs."""
        nodes = list(self.nodes)
        node_set = set(map(id, nodes))
        state: dict[int, int] = {}
        ordered: list[OpNode] = []

        def visit(node: OpNode) -> None:
            marker = state.get(id(node), 0)
            if marker == 1:
                raise ValueError("Graph contains a cyclic producer dependency.")
            if marker == 2:
                return
            state[id(node)] = 1
            for value in node.inputs:
                producer = value.producer
                if producer is not None and id(producer) in node_set:
                    visit(producer)
            state[id(node)] = 2
            ordered.append(node)

        for node in nodes:
            visit(node)
        return ordered

    def validate_acyclic(self) -> None:
        """Validate the graph invariant required by optimizers and backends."""
        self.topological_sort()

    # -- outputs ----------------------------------------------------------

    def set_outputs(self, outputs: list[TensorValue]) -> None:
        """Designate which tensors are graph outputs."""
        if not isinstance(outputs, (list, tuple)):
            raise TypeError("Outputs must be a list of TensorValues.")
        for t in outputs:
            _require_tensor(t, "graph output")
        self.outputs = list(outputs)

    # -- printing ---------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"Graph(inputs={len(self.inputs)}, nodes={len(self.nodes)}, "
            f"outputs={len(self.outputs)})"
        )

    def __str__(self) -> str:
        lines: list[str] = []
        for t in self.inputs:
            device_str = (
                t.storage.device.value
                if t.storage is not None and t.storage.device is not None
                else "unknown"
            )
            lines.append(
                f"{_fmt_name(t.name)} = Input : {_fmt_tensor_type(t)} @ {device_str}"
            )
        for node in self.nodes:
            op_name = _OP_DISPLAY.get(node.op_type, node.op_type.value)
            in_names = ", ".join(_fmt_name(t.name) for t in node.inputs)
            if len(node.outputs) == 1:
                out = node.outputs[0]
                device_suffix = ""
                if out.storage is not None and out.storage.device is not None:
                    device_suffix = f" @ {out.storage.device.value}"
                lines.append(
                    f"{_fmt_name(out.name)} = {op_name}({in_names}) : "
                    f"{_fmt_tensor_type(out)}{device_suffix}"
                )
            elif len(node.outputs) == 0:
                lines.append(f"{op_name}({in_names})")
            else:
                out_names = ", ".join(_fmt_name(t.name) for t in node.outputs)
                lines.append(f"{out_names} = {op_name}({in_names})")
        if self.outputs:
            out_names = ", ".join(_fmt_name(t.name) for t in self.outputs)
            lines.append(f"return {out_names}")
        return "\n".join(lines)
