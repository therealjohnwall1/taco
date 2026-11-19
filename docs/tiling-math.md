# GEMM tiling math

For output shape `(M, N)`, the launch grid is:

```text
grid_m = ceil(M / BLOCK_M)
grid_n = ceil(N / BLOCK_N)
```

Each program computes a `BLOCK_M x BLOCK_N` output tile. The K reduction loops in increments of `BLOCK_K`, so the iteration count is `ceil(K / BLOCK_K)`. Larger output tiles improve data reuse but increase register pressure; larger K blocks reduce loop overhead but increase shared-memory traffic per pipeline stage.

The implementation estimates pipelined FP32 operand-tile footprint as:

```text
(BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * 4 * num_stages
```

Shape-aware selection narrows blocks for skinny matrices and widens them when enough output parallelism exists. `wave_efficiency` estimates tail-wave utilization by comparing total launched blocks with the number of full SM waves.
