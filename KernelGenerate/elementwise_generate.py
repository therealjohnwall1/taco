"""Generate simple standalone Triton elementwise kernels for unfused baselines."""

from __future__ import annotations

from IR_Definition.ir import OpType


def generate_elementwise_kernel_source(op_type: OpType, shape: tuple[int, ...]) -> str:
    """Return source for one standalone BiasAdd/ReLU/GELU elementwise kernel."""
    if op_type not in {OpType.BIAS_ADD, OpType.RELU, OpType.GELU}:
        raise ValueError(f"Unsupported standalone elementwise op {op_type.value}.")
    if len(shape) != 2:
        raise ValueError(f"Standalone elementwise kernels require rank-2 shapes, got {shape}.")
    m, n = shape
    total = m * n
    params = "x_ptr, out_ptr, bias_ptr" if op_type == OpType.BIAS_ADD else "x_ptr, out_ptr"
    lines = [
        '"""Generated standalone elementwise kernel. Do not edit."""',
        "",
        "import triton",
        "import triton.language as tl",
        "",
        "",
        "@triton.jit",
        f"def elementwise_kernel({params}, BLOCK: tl.constexpr):",
        "    pid = tl.program_id(0)",
        "    offs = pid * BLOCK + tl.arange(0, BLOCK)",
        f"    mask = offs < {total}",
        "    x = tl.load(x_ptr + offs, mask=mask, other=0.0)",
    ]
    if op_type == OpType.BIAS_ADD:
        lines.extend([
            "    bias = tl.load(bias_ptr + (offs % " + str(n) + "), mask=mask, other=0.0)",
            "    y = x + bias",
        ])
    elif op_type == OpType.RELU:
        lines.append("    y = tl.maximum(x, 0.0)")
    else:
        lines.append("    y = x * tl.sigmoid(1.5957691216 * (x + 0.044715 * x * x * x))")
    lines.extend([
        "    tl.store(out_ptr + offs, y, mask=mask)",
        "",
    ])
    return "\n".join(lines)
