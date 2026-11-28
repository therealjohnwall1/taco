"""Generate executable tiled Triton kernels for supported GEMM epilogues."""

from __future__ import annotations

from dataclasses import dataclass

from IR_Definition.ir import OpType, TensorValue
from KernelGenerate.fusion import GemmEpiloguePlan, match_gemm_epilogue
from KernelGenerate.tiling import TileConfig, choose_tile_config


@dataclass(frozen=True)
class CodegenOptions:
    """Small source-generation controls used by tests and debug artifacts."""

    kernel_name: str = "fused_gemm_kernel"
    emit_metadata: bool = True

    def validate(self) -> "CodegenOptions":
        if not self.kernel_name.isidentifier():
            raise ValueError(f"kernel_name must be a valid identifier, got {self.kernel_name!r}")
        return self


def _epilogue_load(
    index: int,
    operand: TensorValue,
    output_shape: tuple[int, int],
) -> str:
    _m, n = output_shape
    if len(operand.shape) == 1:
        return (
            f"ep{index}_val = tl.load(ep{index}_ptr + offs_n, "
            f"mask=offs_n < {n}, other=0.0)"
        )
    return (
        f"ep{index}_val = tl.load("
        f"ep{index}_ptr + offs_m[:, None] * {n} + offs_n[None, :], "
        "mask=out_mask, other=0.0)"
    )


def _epilogue_use(index: int, operand: TensorValue) -> str:
    if len(operand.shape) == 1:
        return f"ep{index}_val[None, :]"
    return f"ep{index}_val"


def _emit_epilogue(plan: GemmEpiloguePlan) -> list[str]:
    input_indices = {
        operand.name: i for i, operand in enumerate(plan.epilogue_inputs)
    }
    lines: list[str] = []
    for i, operand in enumerate(plan.epilogue_inputs):
        lines.append("    " + _epilogue_load(i, operand, plan.output.shape))

    for epilogue in plan.epilogues:
        op_type = epilogue.node.op_type
        if op_type == OpType.BIAS_ADD:
            assert epilogue.external is not None
            rhs = _epilogue_use(input_indices[epilogue.external.name], epilogue.external)
            lines.append(f"    acc = acc + {rhs}")
        elif op_type == OpType.ADD:
            assert epilogue.external is not None
            rhs = _epilogue_use(input_indices[epilogue.external.name], epilogue.external)
            lines.append(f"    acc = acc + {rhs}")
        elif op_type == OpType.MULTIPLY:
            assert epilogue.external is not None
            rhs = _epilogue_use(input_indices[epilogue.external.name], epilogue.external)
            lines.append(f"    acc = acc * {rhs}")
        elif op_type == OpType.RELU:
            lines.append("    acc = tl.maximum(acc, 0.0)")
        elif op_type == OpType.GELU:
            lines.append(
                "    acc = acc * tl.sigmoid(1.5957691216 * (acc + 0.044715 * acc * acc * acc))"
            )
        else:
            raise ValueError(f"Unsupported fused epilogue op {op_type}.")
    return lines


def generate_tiled_kernel_source(
    plan: GemmEpiloguePlan,
    config: TileConfig | None = None,
    options: CodegenOptions | None = None,
) -> str:
    """Return Python source for one statically shaped fused GEMM kernel."""
    if config is None:
        config = choose_tile_config(*plan.shape)
    config.validate()
    options = (options or CodegenOptions()).validate()

    m, n, k = plan.shape
    epilogue_params = [f"ep{i}_ptr" for i in range(len(plan.epilogue_inputs))]
    params = ["a_ptr", "b_ptr", "out_ptr", *epilogue_params]
    constexprs = [
        "BLOCK_M: tl.constexpr",
        "BLOCK_N: tl.constexpr",
        "BLOCK_K: tl.constexpr",
    ]
    epilogue_lines = _emit_epilogue(plan)

    body = [
        "    pid_m = tl.program_id(0)",
        "    pid_n = tl.program_id(1)",
        "    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)",
        "    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)",
        "    offs_k0 = tl.arange(0, BLOCK_K)",
    ]
    if m % config.block_m == 0:
        body.append("    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)")
    if n % config.block_n == 0:
        body.append("    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)")
    if k % config.block_k == 0:
        body.append("    offs_k0 = tl.max_contiguous(tl.multiple_of(offs_k0, BLOCK_K), BLOCK_K)")
    body += [
        "    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)",
        f"    for k0 in range(0, {k}, BLOCK_K):",
        "        offs_k = k0 + offs_k0",
        "        a_mask = (offs_m[:, None] < %d) & (offs_k[None, :] < %d)" % (m, k),
        "        b_mask = (offs_k[:, None] < %d) & (offs_n[None, :] < %d)" % (k, n),
        f"        a = tl.load(a_ptr + offs_m[:, None] * {k} + offs_k[None, :], mask=a_mask, other=0.0)",
        f"        b = tl.load(b_ptr + offs_k[:, None] * {n} + offs_n[None, :], mask=b_mask, other=0.0)",
        '        acc += tl.dot(a, b, input_precision="ieee")',
        f"    out_mask = (offs_m[:, None] < {m}) & (offs_n[None, :] < {n})",
        *epilogue_lines,
        f"    tl.store(out_ptr + offs_m[:, None] * {n} + offs_n[None, :], acc, mask=out_mask)",
    ]

    lines = [
        '"""Generated tiled fused GEMM kernel. Do not edit."""',
        *( [
            f"# shape: M={m}, N={n}, K={k}",
            f"# tile: BLOCK_M={config.block_m}, BLOCK_N={config.block_n}, BLOCK_K={config.block_k}, num_warps={config.num_warps}, num_stages={config.num_stages}",
        ] if options.emit_metadata else [] ),
        "",
        "import triton",
        "import triton.language as tl",
        "",
        "",
        "@triton.jit",
        f"def {options.kernel_name}({', '.join(params)}, {', '.join(constexprs)}):",
        *body,
        "",
    ]
    return "\n".join(lines)


def generate_tiled_kernel(
    graph,
    config: TileConfig | None = None,
) -> str:
    """Match a graph and generate its tiled fused kernel source."""
    return generate_tiled_kernel_source(match_gemm_epilogue(graph), config)
