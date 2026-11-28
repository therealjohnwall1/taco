"""
e2e test of the dsl to graph ir to trition code generation(non optimized for now)

Triton is not a repo dependency: the generated source is only syntax-checked.
"""

import numpy as np

from DSL import Tensor, gelu
from IR_generator import lower_to_ir
from KernelGenerate.generate import generate


def _t(shape):
    return Tensor(np.zeros(shape, dtype=np.float32))


def test_e2e_dsl_to_triton_source():
    a = _t((4, 3))
    b = _t((3, 5))
    bias = _t((5,))
    graph = lower_to_ir(gelu(a @ b + bias))

    src = generate(graph)
    compile(src, "<generated>", "exec")  # syntax check without importing triton

    assert "@triton.jit" in src
    assert "fused_kernel(" in src
    assert "tl.dot(" in src
    assert "tl.expand_dims(" in src
    assert "tl.sigmoid(" in src  # tanh-approximation GELU
    assert src.count("tl.store(") == 1


def test_e2e_matmul_chain_to_triton_source():
    x, a = _t((4, 3)), _t((3, 5))
    src = generate(lower_to_ir((x @ a) @ _t((5, 2))))
    assert src.count("tl.dot(") == 2
    compile(src, "<generated>", "exec")
