"""Shape-aware tile selection for fused FP32 GEMM kernels."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TilePolicy(Enum):
    """Tile selection strategy used for fused GEMM compilation."""

    FIXED = "fixed"
    SHAPE_AWARE = "shape_aware"


@dataclass(frozen=True)
class MatrixShape:
    """Matrix dimensions and simple aspect-ratio classification."""

    m: int
    n: int
    k: int

    @property
    def aspect_ratio(self) -> float:
        return self.m / self.n

    @property
    def classification(self) -> str:
        if self.m <= 32 or self.n <= 32:
            return "skinny"
        if self.m >= 4 * self.n:
            return "tall"
        if self.n >= 4 * self.m:
            return "wide"
        return "square"


@dataclass(frozen=True)
class TileConfig:
    """Triton launch configuration for one statically shaped GEMM."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int

    def validate(self) -> "TileConfig":
        for name in ("block_m", "block_n", "block_k"):
            value = getattr(self, name)
            if value < 16 or value & (value - 1):
                raise ValueError(f"{name} must be a power of two >= 16, got {value}.")
        if self.num_warps not in (1, 2, 4, 8, 16):
            raise ValueError(f"num_warps must be a power of two in [1, 16], got {self.num_warps}.")
        if not 1 <= self.num_stages <= 5:
            raise ValueError(f"num_stages must be in [1, 5], got {self.num_stages}.")
        return self

    @property
    def shared_memory_bytes(self) -> int:
        """Pipelined FP32 A/B tile footprint used by the shared-memory heuristic."""
        return (self.block_m * self.block_k + self.block_k * self.block_n) * 4 * self.num_stages

    def grid_size(self, m: int, n: int) -> tuple[int, int]:
        """Return the 2D launch grid needed to cover an M-by-N output."""
        if m <= 0 or n <= 0:
            raise ValueError("grid dimensions must be positive")
        return ((m + self.block_m - 1) // self.block_m, (n + self.block_n - 1) // self.block_n)


def _output_block(dim: int) -> int:
    if dim <= 16:
        return 16
    if dim <= 64:
        return 32
    if dim <= 256:
        return 64
    return 128


# Common transformer FFN proportions: expansion is (batch, 4H, H), projection
# is (batch, H, 4H). The table intentionally stays conservative for FP32.
_TRANSFORMER_FFN_TILES = {
    (512, 3072, 768): TileConfig(128, 128, 32, 8, 3),
    (512, 768, 3072): TileConfig(128, 64, 32, 4, 3),
    (512, 4096, 1024): TileConfig(128, 128, 32, 8, 3),
    (512, 1024, 4096): TileConfig(128, 64, 32, 4, 3),
    (1024, 4096, 1024): TileConfig(128, 128, 32, 8, 3),
    (1024, 1024, 4096): TileConfig(128, 64, 32, 4, 3),
}


def transformer_ffn_tile(m: int, n: int, k: int) -> TileConfig | None:
    """Return a measured-style tile lookup for standard transformer FFN shapes."""
    return _TRANSFORMER_FFN_TILES.get((m, n, k))


def choose_tile_config(m: int, n: int, k: int) -> TileConfig:
    """Choose a deterministic tile shape from matrix dimensions.

    The heuristic favors larger output tiles once enough parallelism exists,
    while keeping small/skinny matrices on narrow tiles. K blocks grow only
    when the reduction dimension is large enough to benefit from them.
    """
    for name, dim in (("M", m), ("N", n), ("K", k)):
        if not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"{name} must be a positive integer, got {dim!r}.")

    lookup = transformer_ffn_tile(m, n, k)
    if lookup is not None:
        return lookup

    block_m = _output_block(m)
    block_n = _output_block(n)

    # Very small output tiles do not need wide K stages. Deep reductions use
    # wider K blocks to reduce loop overhead and improve data reuse.
    if k <= 32:
        block_k = 16
    elif k <= 256:
        block_k = 32
    else:
        block_k = 64

    tile_items = block_m * block_n
    if tile_items <= 32 * 32:
        num_warps = 2
    elif tile_items <= 64 * 64:
        num_warps = 4
    else:
        num_warps = 8

    # FP32 operand tiles are larger than FP16 tiles, so keep the pipeline
    # conservative. Small K loops gain little from an extra stage.
    num_stages = 2 if k <= 128 else 3

    # Keep the two pipelined operand tiles within a conservative shared-memory
    # budget. This matters on consumer RTX cards even though the exact limit is
    # architecture dependent.
    shared_budget = 96 * 1024
    while (block_m * block_k + block_k * block_n) * 4 * num_stages > shared_budget:
        if block_k > 16:
            block_k //= 2
        elif num_stages > 1:
            num_stages -= 1
        else:
            raise ValueError("tile configuration cannot fit shared-memory budget")

    return TileConfig(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    ).validate()


def wave_efficiency(m: int, n: int, config: TileConfig, num_sms: int = 80) -> float:
    """Estimate tail-wave efficiency for a 2D GEMM launch on ``num_sms`` SMs."""
    if num_sms <= 0:
        raise ValueError("num_sms must be positive")
    blocks = config.grid_size(m, n)
    total_blocks = blocks[0] * blocks[1]
    waves = (total_blocks + num_sms - 1) // num_sms
    return total_blocks / (waves * num_sms)


def fixed_tile_config() -> TileConfig:
    """Baseline used by benchmarks to isolate the shape-aware heuristic."""
    return TileConfig(
        block_m=128,
        block_n=128,
        block_k=32,
        num_warps=8,
        num_stages=3,
    ).validate()
