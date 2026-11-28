"""Recognize GEMM-centered graphs that can execute as one fused kernel."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from IR_Definition.ir import Graph, OpNode, OpType, TensorValue


class UnsupportedFusionError(ValueError):
    """Raised when a graph is outside the fused GEMM backend's scope."""


class FusionPattern(Enum):
    """High-level fused GEMM pattern represented by an epilogue plan."""

    MATMUL = "matmul"
    MATMUL_BIAS = "matmul_bias"
    MATMUL_BIAS_RELU = "matmul_bias_relu"
    MATMUL_BIAS_GELU = "matmul_bias_gelu"
    MATMUL_EPILOGUE = "matmul_epilogue"


@dataclass(frozen=True)
class EpilogueOp:
    node: OpNode
    external: TensorValue | None = None


@dataclass(frozen=True)
class GemmEpiloguePlan:
    graph: Graph
    matmul: OpNode
    epilogues: tuple[EpilogueOp, ...]
    output: TensorValue

    @property
    def lhs(self) -> TensorValue:
        return self.matmul.inputs[0]

    @property
    def rhs(self) -> TensorValue:
        return self.matmul.inputs[1]

    @property
    def shape(self) -> tuple[int, int, int]:
        m, k = self.lhs.shape
        n = self.rhs.shape[1]
        return m, n, k


    @property
    def pattern(self) -> FusionPattern:
        kinds = [op.node.op_type for op in self.epilogues]
        if not kinds:
            return FusionPattern.MATMUL
        if kinds == [OpType.BIAS_ADD]:
            return FusionPattern.MATMUL_BIAS
        if kinds == [OpType.BIAS_ADD, OpType.RELU]:
            return FusionPattern.MATMUL_BIAS_RELU
        if kinds == [OpType.BIAS_ADD, OpType.GELU]:
            return FusionPattern.MATMUL_BIAS_GELU
        return FusionPattern.MATMUL_EPILOGUE

    @property
    def epilogue_inputs(self) -> tuple[TensorValue, ...]:
        seen: set[str] = set()
        ordered: list[TensorValue] = []
        for epilogue in self.epilogues:
            operand = epilogue.external
            if operand is not None and operand.name not in seen:
                seen.add(operand.name)
                ordered.append(operand)
        return tuple(ordered)


@dataclass(frozen=True)
class FusionAnalysis:
    """Structured fusion legality result for diagnostics and compile reports."""

    matched: bool
    reason: str | None
    plan: GemmEpiloguePlan | None


def analyze_fusion(graph: Graph) -> FusionAnalysis:
    """Return fusion legality without requiring callers to catch exceptions."""
    try:
        return FusionAnalysis(True, None, match_gemm_epilogue(graph))
    except UnsupportedFusionError as exc:
        return FusionAnalysis(False, str(exc), None)


def _is_graph_input(graph: Graph, value: TensorValue) -> bool:
    return value.producer is None and any(t is value for t in graph.inputs)


def _reject(reason: str) -> UnsupportedFusionError:
    return UnsupportedFusionError(f"Graph is not a supported fused GEMM epilogue: {reason}.")


def match_gemm_epilogue(graph: Graph) -> GemmEpiloguePlan:
    """Match one MatMul followed by a linear elementwise epilogue chain.

    Supported epilogue nodes are BiasAdd, elementwise Add/Multiply with graph
    inputs, ReLU, and GELU. MatMul operands must be graph inputs. This narrow
    contract is intentional: it is the workload class promised by the project
    proposal and avoids silently generating incorrect code for general DAGs.
    """
    if len(graph.outputs) != 1:
        raise _reject("expected exactly one graph output")

    current = graph.outputs[0]
    reversed_epilogues: list[OpNode] = []

    while current.producer is not None and current.producer.op_type != OpType.MATMUL:
        node = current.producer
        if node.op_type not in {
            OpType.BIAS_ADD,
            OpType.ADD,
            OpType.MULTIPLY,
            OpType.RELU,
            OpType.GELU,
        }:
            raise _reject(f"unsupported epilogue op {node.op_type.value}")
        produced_inputs = [t for t in node.inputs if t.producer is not None]
        if len(produced_inputs) != 1:
            raise _reject(f"{node.op_type.value} must consume exactly one prior graph value")
        reversed_epilogues.append(node)
        current = produced_inputs[0]

    matmul = current.producer
    if matmul is None or matmul.op_type != OpType.MATMUL:
        raise _reject("output chain does not start with MatMul")
    if matmul.outputs[0] is not current:
        raise _reject("internal MatMul output mismatch")

    epilogue_nodes = list(reversed(reversed_epilogues))
    if len(graph.nodes) != len(epilogue_nodes) + 1:
        raise _reject("graph contains nodes outside the fused output chain")

    if not all(_is_graph_input(graph, operand) for operand in matmul.inputs):
        raise _reject("MatMul operands must be graph inputs")

    m, n, _k = matmul.inputs[0].shape[0], matmul.inputs[1].shape[1], matmul.inputs[0].shape[1]
    output_shape = (m, n)
    chain_value = matmul.outputs[0]
    epilogues: list[EpilogueOp] = []

    for node in epilogue_nodes:
        external: TensorValue | None = None
        if node.op_type in (OpType.RELU, OpType.GELU):
            if len(node.inputs) != 1 or node.inputs[0] is not chain_value:
                raise _reject(f"{node.op_type.value} is outside the linear epilogue chain")
        elif node.op_type == OpType.BIAS_ADD:
            if len(node.inputs) != 2 or node.inputs[0] is not chain_value:
                raise _reject("BiasAdd must consume the previous chain value first")
            external = node.inputs[1]
            if not _is_graph_input(graph, external):
                raise _reject("BiasAdd operand must be a graph input")
            if tuple(external.shape) != (n,):
                raise _reject(f"BiasAdd operand must have shape ({n},), got {external.shape}")
        elif node.op_type in (OpType.ADD, OpType.MULTIPLY):
            if len(node.inputs) != 2:
                raise _reject(f"{node.op_type.value} expects two inputs")
            if node.inputs[0] is chain_value:
                external = node.inputs[1]
            elif node.inputs[1] is chain_value:
                external = node.inputs[0]
            else:
                raise _reject(f"{node.op_type.value} is outside the linear epilogue chain")
            if not _is_graph_input(graph, external):
                raise _reject(f"{node.op_type.value} operand must be a graph input")
            if tuple(external.shape) != output_shape:
                raise _reject(
                    f"{node.op_type.value} operand must have shape {output_shape}, got {external.shape}"
                )
        else:
            raise _reject(f"unsupported epilogue op {node.op_type.value}")

        if tuple(node.outputs[0].shape) != output_shape:
            raise _reject(
                f"epilogue shape must remain {output_shape}, got {node.outputs[0].shape}"
            )
        epilogues.append(EpilogueOp(node=node, external=external))
        chain_value = node.outputs[0]

    return GemmEpiloguePlan(
        graph=graph,
        matmul=matmul,
        epilogues=tuple(epilogues),
        output=graph.outputs[0],
    )
