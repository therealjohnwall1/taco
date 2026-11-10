# Triton memory hierarchy notes

The fused GEMM kernel keeps the accumulator in registers while loading one `BLOCK_M x BLOCK_K` A tile and one `BLOCK_K x BLOCK_N` B tile per iteration. Triton stages those operand tiles through shared memory before `tl.dot` consumes them.

Global memory traffic is dominated by the initial A/B reads and final output store. Fusing bias addition and activation avoids writing the unfused GEMM output to global memory and reading it back for each epilogue kernel. This is the main memory-bandwidth benefit measured by the benchmark harness.

Boundary masks are required whenever M, N, or K is not divisible by its block size. Masked loads use `other=0.0`, which preserves the GEMM reduction because zero-filled K tails contribute nothing to the accumulator.
