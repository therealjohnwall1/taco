"""Lower the DSL lazy Tensor DAG to the Graph IR.

Architecture:

    DSL Tensor DAG -> IR_generator.lower_to_ir -> IR_Definition Graph

DSL and IR_Definition never import each other. This module is the only
bridge: it imports both layers and translates between them.
"""

from __future__ import annotations

import numpy as np

from DSL.tensor import OpType as DSLopType
from DSL.tensor import Tensor as DSLTensor
from IR_Definition.ir import Device, Graph
from IR_Definition.ir import TensorValue as IRTensor


def _check_dsl_dtype(t: DSLTensor) -> str:
    """DSL only supports float32; translate to the IR's dtype string."""
    if t.dtype != np.dtype(np.float32):
        raise ValueError(
            f"Unsupported DSL dtype {t.dtype!r}: only float32 is supported."
        )
    return "float32"


def _lower_add(graph: Graph, lhs: DSLTensor, rhs: DSLTensor,
               lhs_ir: IRTensor, rhs_ir: IRTensor) -> IRTensor:
    """Classify a DSL ADD as IR Add or IR BiasAdd; reject other broadcasts."""
    a = tuple(lhs.shape)
    b = tuple(rhs.shape)
    if a == b:
        return graph.add(lhs_ir, rhs_ir)
    if len(a) == 2 and len(b) == 1 and a[1] == b[0]:
        return graph.bias_add(lhs_ir, rhs_ir)
    if len(b) == 2 and len(a) == 1 and b[1] == a[0]:
        # Addition is commutative; IR BiasAdd expects (matrix, bias).
        return graph.bias_add(rhs_ir, lhs_ir)
    raise ValueError(
        f"DSL ADD uses broadcasting pattern {a} + {b}, "
        "which is not supported by the current IR"
    )


def lower_to_ir(outputs: DSLTensor | list[DSLTensor] | tuple[DSLTensor, ...],
                device: Device | str = Device.CUDA) -> Graph:
    """Lower a DSL Tensor (or list of Tensors) to a Graph IR.

    Uses depth-first postorder traversal with memoization on object identity
    so shared DSL Tensors lower to a single IR TensorValue.
    """
    if isinstance(outputs, DSLTensor):
        roots: list[DSLTensor] = [outputs]
    elif isinstance(outputs, (list, tuple)) and all(isinstance(t, DSLTensor) for t in outputs):
        roots = list(outputs)
        if len(roots) == 0:
            raise ValueError("lower_to_ir requires at least one output Tensor.")
    else:
        raise TypeError(
            "lower_to_ir expects a DSL Tensor or a list/tuple of DSL Tensors, "
            f"got {type(outputs).__name__}."
        )

    graph = Graph()
    lowered: dict[int, IRTensor] = {}
    input_counter = 0

    def _lower(t: DSLTensor) -> IRTensor:
        nonlocal input_counter
        key = id(t)
        if key in lowered:
            return lowered[key]
        if not isinstance(t, DSLTensor):
            raise TypeError(f"Expected DSL Tensor, got {type(t).__name__}.")

        if t.op is None:
            # Leaf: one Graph input with a deterministic name.
            _check_dsl_dtype(t)
            name = f"input{input_counter}"
            input_counter += 1
            ir_value = graph.input(
                name,
                shape=tuple(t.shape),
                device=device,
                dtype="float32",
            )
            if tuple(ir_value.shape) != tuple(t.shape):
                raise RuntimeError(
                    f"Internal consistency error: DSL leaf shape {tuple(t.shape)} "
                    f"!= IR shape {tuple(ir_value.shape)}."
                )
            lowered[key] = ir_value
            return ir_value

        # Computed: lower inputs first (postorder), then apply the IR helper
        # so the IR itself validates and infers the result shape.
        ir_inputs = [_lower(inp) for inp in t.inputs]
        op = t.op

        if op == DSLopType.MATMUL:
            ir_out = graph.matmul(ir_inputs[0], ir_inputs[1])
        elif op == DSLopType.ADD:
            ir_out = _lower_add(graph, t.inputs[0], t.inputs[1],
                                ir_inputs[0], ir_inputs[1])
        elif op == DSLopType.MUL:
            ir_out = graph.multiply(ir_inputs[0], ir_inputs[1])
        elif op == DSLopType.RELU:
            ir_out = graph.relu(ir_inputs[0])
        elif op == DSLopType.GELU:
            ir_out = graph.gelu(ir_inputs[0])
        else:
            raise ValueError(f"Unsupported DSL operation {op!r} during lowering.")

        if tuple(ir_out.shape) != tuple(t.shape):
            raise RuntimeError(
                f"Internal consistency error: DSL tensor shape {tuple(t.shape)} "
                f"!= IR inferred shape {tuple(ir_out.shape)} for op {op!r}."
            )
        lowered[key] = ir_out
        return ir_out

    ir_outputs = [_lower(r) for r in roots]
    graph.set_outputs(ir_outputs)
    return graph
