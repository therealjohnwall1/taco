"""Compiler diagnostics for graph structure, memory traffic, and arithmetic intensity."""

from __future__ import annotations

from dataclasses import dataclass

from IR_Definition.ir import Graph, OpType

FP32_BYTES = 4


@dataclass(frozen=True)
class NodeStats:
    """Estimated work and memory traffic for one IR node."""

    name: str
    op_type: str
    flops: int
    bytes_moved: int

    @property
    def arithmetic_intensity(self) -> float:
        """FLOPs per byte moved; zero when the node moves no memory."""
        return self.flops / self.bytes_moved if self.bytes_moved else 0.0


def _numel(shape: tuple[int, ...]) -> int:
    value = 1
    for dim in shape:
        value *= dim
    return value


def estimate_node_stats(graph: Graph) -> list[NodeStats]:
    """Estimate FLOPs and FP32 bytes moved for each node in graph order."""
    rows: list[NodeStats] = []
    for node in graph.nodes:
        out = node.outputs[0]
        out_elems = _numel(out.shape)
        input_bytes = sum(_numel(t.shape) * FP32_BYTES for t in node.inputs)
        output_bytes = out_elems * FP32_BYTES
        if node.op_type == OpType.MATMUL:
            m, k = node.inputs[0].shape
            _, n = node.inputs[1].shape
            flops = 2 * m * n * k
        elif node.op_type in {OpType.BIAS_ADD, OpType.ADD, OpType.MULTIPLY, OpType.RELU}:
            flops = out_elems
        elif node.op_type == OpType.GELU:
            # tanh approximation is several elementwise flops plus one tanh.
            flops = 8 * out_elems
        else:
            flops = 0
        rows.append(
            NodeStats(
                name=out.name,
                op_type=node.op_type.value,
                flops=flops,
                bytes_moved=input_bytes + output_bytes,
            )
        )
    return rows


def format_stats_table(graph: Graph) -> str:
    """Format node-level diagnostics as an ASCII table."""
    rows = estimate_node_stats(graph)
    header = f"{'node':<10} {'op':<12} {'flops':>14} {'bytes':>14} {'flops/byte':>11}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.name:<10} {row.op_type:<12} {row.flops:>14} "
            f"{row.bytes_moved:>14} {row.arithmetic_intensity:>11.3f}"
        )
    return "\n".join(lines)
