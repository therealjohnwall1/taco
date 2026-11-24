"""Small end-to-end compiler demonstration used by the final presentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from compiler import compile_and_run
from diagnostics import format_stats_table
from IR_Definition.ir import Graph


def build_demo_graph() -> Graph:
    graph = Graph()
    a = graph.input("A", (8, 16))
    b = graph.input("B", (16, 4))
    bias = graph.input("bias", (4,))
    graph.set_outputs([graph.relu(graph.bias_add(graph.matmul(a, b), bias))])
    return graph


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile and run one fused GEMM epilogue graph.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    inputs = {
        "A": rng.normal(size=(8, 16)).astype(np.float32),
        "B": rng.normal(size=(16, 4)).astype(np.float32),
        "bias": rng.normal(size=(4,)).astype(np.float32),
    }
    graph = build_demo_graph()
    print(format_stats_table(graph))
    result = compile_and_run(graph, inputs, device=args.device, verbose=args.verbose)
    print(f"backend={result.backend} output_shape={result.outputs[0].shape}")
    print(result.outputs[0])


if __name__ == "__main__":
    main()
