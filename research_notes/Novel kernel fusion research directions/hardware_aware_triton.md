# Hardware-Aware GPU Optimization Techniques Feasible in Triton on a Single RTX GPU (with Focus on Fused GEMM-Epilogue Kernels)

Scope note: This survey targets a single consumer NVIDIA RTX GPU (assume Ampere sm_86/RTX 30-series or Ada sm_89/RTX 40-series), Triton + Python, FP32 static-shape GEMM with fused epilogue (Add/Mul/ReLU/GELU). Features that exist only on Hopper (sm_90) or Blackwell (sm_100/sm_120) are explicitly flagged. Sources are labeled by type: official docs/vendor blog, peer-reviewed paper, source-code/repo, or forum/blog (lower reliability).

## Q1. Persistent kernels, split-K, stream-K, and tile scheduling: how they work, when they help, and Triton support

### Takeaway
Persistent and work-centric (Stream-K) decompositions mainly fix *wave quantization* — the under-utilization when the number of output tiles is not a multiple of the SM count — and they help most on small or irregular M,N (especially small M×N with large K). Persistent kernels are shipped and mature in Triton; Stream-K is *not* in mainline upstream NVIDIA Triton but exists in ROCm/Triton and tritonBLAS and is implementable in ~weeks in plain Triton (with known pitfalls).

### Cited Findings
- Persistent kernels assign multiple output tiles to each program; the tutorial shows a 1D launch of `min(NUM_SMS, num_tiles)` programs looping over tiles. The Triton "Persistent Matmul" tutorial ships naive/persistent/TMA/CLC variants; the CLC variant requires compute capability ≥ 10.0 (Blackwell) and FP8 requires ≥ 9.0; and the tutorial "will fail on devices with a small shared memory size, such as RTX-4090" — [Triton docs](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)
- Persistence replaces hardware block scheduling with a (typically) static schedule, enabling cross-tile overlap at the cost of dynamic load-balancing; "Persistent kernels tend to benefit smaller problem sizes, but still deliver benefits for large problem sizes." — [Triton Gluon Persistence tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/persistence.html)
- Stream-K partitions the aggregate MAC-loop iterations evenly across a fixed grid of CTAs (not tiles); grid `g` CTAs each take a contiguous range in the m→n→k linearization, crossing tile boundaries. — [Stream-K, arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- Stream-K measured results (A100, 108 SM, power locked to 400 W, clocks 1005 MHz): up to 14× and 6.7× peak speedup and avg 1.23× (FP64) / 1.63× (FP16→FP32) over data-parallel CUTLASS; up to 5.63× (FP64) and 14.7× (FP16) in strong-scaling cases (small M×N, large K); evaluated over 32,824 GEMM geometries; open-sourced in CUTLASS 2.11, reproducible with CUDA 11.8. — [Stream-K, arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- Stream-K's overheads "scale with processor width (rather than output tiles)" because splitting seams are bounded by the number of cores; a two-tile Stream-K + data-parallel hybrid is used in the implementation. — [Stream-K, arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- Wave quantization motivation: a 384×384×128 GEMM tiled into nine 128×128 tiles on 4 SMs caps at 75% utilization; Stream-K plans to nearly 100% using the same large tile. — [Stream-K paper (figures/PDF)](https://export.arxiv.org/pdf/2301.03598v1.pdf)
- Triton split-K produces large numerical errors in practice due to non-deterministic FP accumulation order across partial sums (thread discussion; not a doc). — [Triton issue #2897](https://github.com/triton-lang/triton/issues/2897)
- A plain-Triton Stream-K attempt was reported "very slow mostly because of if/else inside for loop" (branchy partial-tile handling). — [Triton issue #1393](https://github.com/triton-lang/triton/issues/1393)
- `tritonBLAS` (ROCm/AMD) ships `persistent_matmul`, `streamk_matmul`, and work-stealing (`ws_`) variants selectable via `enable_streamk`/`work_stealing` flags, with a heuristic `OrigamiMatmulSelector`. Biased epilogue (`bias_ptr`) is supported. This is AMD-focused code, not upstream NVIDIA. — [tritonBLAS source](https://rocm.github.io/tritonBLAS/_modules/tritonblas/matmul.html)
- ROCm/Triton has an active Stream-K line: "stream-k v0.4" (Dec 2024) and a Feb 2026 PR adding 4- and 8-warp Stream-K Gluon kernels that use atomic spinning locks for partial-tile accumulation. — [ROCm/triton commit](https://github.com/ROCm/triton/commit/80626a9d33e1213d60988b9021e4d867e3d7face); [Triton PR #9370](https://github.com/triton-lang/triton/pull/9370)
- CUTLASS's persistent/Stream-K scheduler exposes `raster_order` (`AlongM`/`AlongN`/`Heuristic`) and `max_swizzle_size` (1/2/4/8); heuristic picks the shorter mode in tile units; swizzle only helps once tile count > SM/swizzle (cutoffs 57/31/15 for 114 SMs). — [Colfax Research CUTLASS tutorial](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/)
- A persistent Triton GEMM lets you define your own tile distribution logic across SMs to improve L2 locality beyond spatial swizzling. — [Yunsheng Ni, "Deep Dive into Triton GEMM Optimization" (blog)](https://niyunsheng.github.io/triton-gemm-tiling-tma/)

### Inferences
- For this project, a *shape-aware* dispatcher (data-parallel for many-wave problems; persistent for few-wave; split-K/Stream-K for small-MN-large-K) is the highest-value scheduling contribution and is implementable with one kernel plus host-side heuristics.
- Mainline upstream Triton does not expose Stream-K as a stable feature; treating Stream-K as "shipped" would be incorrect. It is a research/ROCm feature you would re-implement. This is a genuine gap the paper can fill for the *fused epilogue* case.
- FP32 split-K accumulation-order nondeterminism directly threatens the correctness claims of a fusion compiler; any split-K/Stream-K path needs a reduction order fixed (or an error bound reported) to keep FP32-vs-FP64 claims honest.

### Gaps
- No primary source found quantifying Stream-K speedups on a *consumer* RTX GPU (the paper uses A100). Whether the 14× strong-scaling wins transfer to 76–84-SM Ada/Ampere parts is unknown.
- No shipped upstream-NVIDIA-Triton Stream-K kernel reference was found; only ROCm forks and tritonBLAS.
- No source found on Stream-K *combined with a fused elementwise epilogue* (only bias-style epilogues in tritonBLAS).

## Q2. Memory-system techniques: L2 swizzling, block ordering, async copies, software pipelining (num_stages), TMA, shared-memory reuse — what Triton exposes on RTX

### Takeaway
On RTX (Ampere/Ada) the whole *non-TMA* memory toolkit is available and portable: `cp.async`-style async copies via automatic software pipelining (`num_stages`), grouped/panel block re-ordering (`GROUP_SIZE_M`) for L2, and shared-memory double/multi-buffering. TMA, thread-block clusters, and `num_ctas` are Hopper/Blackwell-only and are unavailable on sm_86/sm_89.

### Cited Findings
- `num_stages` = depth of the software pipeline; Triton pipelines loops using the asynchronous copy instruction and prefetches future iterations into shared memory, so shared memory use grows linearly with `num_stages`. — [Triton discussion #512](https://github.com/triton-lang/triton/discussions/512)
- `num_stages` is documentedas "the number of stages that the compiler should use when software-pipelining loops. Mostly useful for matrix multiplication workloads on SM80+ GPUs." `num_ctas` is "number of blocks in a block cluster. SM90+ only." — [Triton Config docs](https://triton-lang.org/main/python-api/generated/triton.Config.html)
- Triton's pipeliner converts `tt.load` into async global→shared copies, multi-buffers shared memory, computes buffer depth from def-use stage distance, and generates prologue/kernel/epilogue. — [Triton DeepWiki, Loop Pipelining](https://deepwiki.com/triton-lang/triton/4.4-loop-pipelining-and-software-pipelining)
- Recommended `num_stages` (AMD guidance, but conceptually applicable): GEMM with direct loads → 2; indirect loads → 3; **fused/compute-bound GEMM → 1** because fused GEMMs have ≥3 inputs and more stages cause register spills; memory-bound fused GEMMs → 2. — [ROCm Triton perf wiki](https://github-wiki-see.page/m/ROCm/triton/wiki/General-Guide-of-AMD-Triton-Performance-Optimization)
- The standard Triton matmul uses grouped ordering with `GROUP_SIZE_M` to reorder program IDs for L2 reuse; the tutorial explicitly teaches "Program re-ordering for improved L2 cache hit rate." — [Triton Matrix Multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
- CUTLASS confirms threadblock rasterization maps consecutively launched blocks to packed 2D regions to reuse L2, with several swizzle functions and no single best option. — [CUTLASS Efficient GEMM docs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html); [CUTLASS threadblock swizzle source](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/threadblock/threadblock_swizzle.h)
- Panel/snake swizzling in Triton is a pure `pid_m`/`pid_n` remap; dynamic panel swizzle groups along the longer output dimension (`IS_M_MAJOR` constexpr). — [Yunsheng Ni blog](https://niyunsheng.github.io/triton-gemm-tiling-tma/)
- TMA is a Hopper (H100) hardware unit; Triton exposes it via an experimental API; TMA can also multicast to other CTAs' shared memory within a cluster. — [PyTorch "Deep Dive on the Hopper TMA Unit"](https://pytorch.org/blog/hopper-tma-unit/)
- Evidence that TMA/clusters are unavailable on Ada: on sm_89 (RTX 4070) compiling TMA/cluster code fails with `ptxas ... error: Feature '%clusterid' requires .target sm_90 or higher`; `wgmma` is sm_90-only in public docs. — [Triton issue #2192](https://github.com/triton-lang/triton/issues/2192)
- Ampere/Ada consumer GPUs do have async global↔shared copies, and the async-copy path gives ~15% GEMM speedup in the cited analysis; TMA is the H100 extension. — [Tim Dettmers GPU analysis (blog)](https://timdettmers.com/2023/01/30/which-gpu-for-deep-learning/)
- Thread Block Clusters / distributed shared memory / TMA multicast are Hopper+; clusters are ≤8 blocks portably (16 opt-in on H100); DSMEM lets blocks read each other's shared memory without global-memory staging. — [CUDA Handbook ch.7](https://www.cudahandbook.com/book/ch7/thread-block-clusters-and-distributed-shared-memory); [NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/)
- Cluster Launch Control (CLC) and 2-CTA paired MMA are Blackwell-era features in Triton's Gluon examples (`cluster_launch_control`, two-CTA `tcgen05_mma`). — [Triton 2CTA block-scaled matmul example](https://triton-lang.org/main/getting-started/examples/gluon/2cta-block-scale-matmul.html)
- Nuance/caveat: a controlled Triton swizzle benchmark on an RTX 5080 found the Spearman correlation between *predicted* L2 hit rate and measured TFLOPS to be only 0.045 (non-persistent) / 0.064 (persistent); column-major order was significantly *slower* despite equal predicted hit rate (attributed to DRAM access patterns). — [Lei Mao, "CUDA Thread Block Swizzle" (blog, benchmarked 2026)](https://leimao.github.io/blog/CUDA-Thread-Block-Swizzle/)
- NVIDIA's own thread-group-ID swizzling work showed a case where tiling raised L2 read hit rate 63%→86% and moved a workload from VRAM-latency-limited to SM-limited (~47% gain), but only when VRAM was the top throughput unit and L2 hit rate < ~80%. — [NVIDIA developer blog](https://developer.nvidia.com/blog/optimizing-compute-shaders-for-l2-locality-using-thread-group-id-swizzling/)

### Inferences
- Design guidance for the project: on RTX, rely on automatic pipelining + grouped swizzling and *measure* rather than trust analytic L2 models (the 0.045 correlation is a strong warning). TMA/cluster-based designs are simply out of scope on sm_86/sm_89 and should be listed as future work or a "requires Hopper" footnote.
- The stated tutorial failure on RTX-4090 for the persistent/TMA matmul is a concrete risk: any TMA-flavored tutorial code must be adapted (shrink tiles/SMEM, drop TMA) before it runs at all on Ada.
- Because fused epilogues raise register pressure, the ROCm guidance (`num_stages=1` for compute-bound fused GEMM) is directly relevant: fusion and deep pipelining compete for the same registers.

### Gaps
- No first-party NVIDIA-Triton documentation found that states exactly which async-copy instructions Triton emits on sm_86 vs sm_89 (functional equivalence is inferred from "SM80+" and the async-copy hardware statement; not confirmed at PTX level).
- Quantitative L2-swizzle gains *specifically for fused GEMM epilogues* on RTX were not found.

## Q3. Warp specialization and producer/consumer patterns in Triton: support and maturity

### Takeaway
Triton 3.2 (shipped with PyTorch 2.6) has *automatic* warp specialization enabled by two autotune flags, but the rollout targets Hopper (H100) with TMA/shared-memory producer-consumer and is documented as a Hopper feature; Gluon's explicit warp-specialization API is "only supported on Hopper and newer."

### Cited Findings
- Warp specialization assigns distinct roles (producer/consumer) to warps; Triton 3.2 (PyTorch 2.6) rolled out "fully automated Triton warp specialization," leveraging an initial NVIDIA implementation. — [PyTorch blog "Warp Specialization"](https://pytorch.org/blog/warp-specialization/)
- Enabling it requires two autotune flags: `num_consumer_groups` (number of consumer warp groups; >0 enables WS; only one producer is supported) and `num_buffers_warp_spec`; a working example is in the persistent GEMM tutorial. — [PyTorch blog "Warp Specialization"](https://pytorch.org/blog/warp-specialization/)
- The compiler performs task partitioning, data partitioning across consumer groups (default split along M on H100; falls back to N if the split is smaller than native WGMMA), dataflow pipelining with cyclic shared-memory buffers, and introduces TTGIR ops ProducerAcquire/ProducerCommit/ConsumerWait/ConsumerRelease. — [PyTorch blog "Warp Specialization"](https://pytorch.org/blog/warp-specialization/)
- The automatic WS optimization is in Triton PR #6246 (merged Mar 2025). — [Triton PR #6246](https://github.com/triton-lang/triton/pull/6246)
- Triton example config enabling WS: `num_consumer_groups=2`, `num_buffers_warp_spec=3`, `num_stages=2`, `num_warps=4`. — [Ian's Blog "Warp Specialization"](https://ianbarber.blog/2025/02/16/warp-specialization/)
- WS comes at a cost: extra synchronization overhead, potentially higher shared-memory usage for communication, and higher register pressure. Gluon warp specialization is "only supported on Hopper and newer GPUs." — [Triton Gluon Warp Specialization tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html)
- TMA enables lightweight producer warp-groups (one thread issues a transfer) and lets producers shed registers to consumers; TMA is Hopper hardware. — [PyTorch "Deep Dive on the Hopper TMA Unit"](https://pytorch.org/blog/hopper-tma-unit/)
- The Gluon WS API: `gl.warp_specialize(functions_and_args, worker_num_warps, worker_num_regs)`; default partition keeps `num_warps`, worker partitions may take different warp/reg counts (register reallocation via `maxnreg`); recursive WS is unsupported. — [Triton Gluon warp_specialize API](https://triton-lang.org/main/gluon/api/generated/triton.experimental.gluon.language.warp_specialize.html)

### Inferences
- On an RTX Ada/Ampere part, automatic WS is unlikely to be a reliable win because its data path assumes Hopper TMA + wgmma; the Aspirational plan should treat WS as out-of-scope-on-RTX and cite it as a Hopper-only optimization.
- If a manual producer/consumer pattern is desired without TMA, the only generally-portable path on RTX is a hand-written two-pass split (e.g., separate load warps using `cp.async` via pipelining) — Triton does not expose a clean non-Gluon, non-Hopper WS primitive.
- Register reallocation (producers get 24 regs, consumers get the rest) is the mechanism that would most help *fused* epilogues (which are register-hungry); on RTX this lever is effectively unavailable through the auto path.

### Gaps
- No source found demonstrating automatic Triton WS producing a speedup on sm_86/sm_89; the docs and blog are Hopper-specific. Whether the flags silently no-op or de-optimize on RTX is unverified.

## Q4. Launch overhead and CUDA graphs: when fusion is launch-bound vs memory-bound

### Takeaway
Kernel launch overhead is ~5–6 µs/launch on typical systems (down to a ~constant ~2.5 µs + ~1 ns/node with CUDA 12.6 straight-line graphs on Ampere), so fusion's launch-overhead benefit is real only for many short kernels; otherwise the win is saved memory round-trips (memory-bound) or avoided intermediate reads/writes. CUDA graphs and fusion are complementary, not substitutes.

### Cited Findings
- Classic CUDA Graphs example on V100: a 2.9 µs kernel costs 9.6 µs/launch with per-kernel sync, 3.8 µs when launches overlap, and 3.4 µs with a captured graph; graph creation/instantiation is ~400 µs but amortized once. — [NVIDIA "Getting Started with CUDA Graphs"](https://developer.nvidia.com/blog/cuda-graphs/)
- CUDA 12.6 improvements (RTX 3060, Xeon Silver 4208): straight-line graph repeat launch went from 2 µs + 200 ns/node to "nearly constant" 2.5 µs + ~1 ns/node; graph instantiation dropped 25–40%; end-to-end repeat-launch improved ~11–30% depending on node count. — [NVIDIA "Constant Time Launch for Straight-Line CUDA Graphs"](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements/)
- Measured per-kernel launch overhead ~5.7 µs (naive wall-clock minus CUDA-event execution time); CUDA Graph removed ~6 µs/launch. — [susun blog / cuda-kernel-launch-lab](https://github.com/xiaguan/cuda-kernel-launch-lab) (repo, 2026)
- Four-way comparison (RTX 5070 Ti, CUDA 13.0): naive 52.92 µs, CUDA Graph 46.98 µs, kernel fusion 44.43 µs (removes launch + memory traffic), mega-kernel 43.92 µs, dynamic parallelism 49.35 µs. — [cuda-kernel-launch-lab](https://github.com/xiaguan/cuda-kernel-launch-lab)
- CUDA 10 on Summit: ≥2.2 µs CPU time to launch each kernel on Linux; a pre-defined graph launches many kernels in one operation; small 3D FFT improved 25% end-to-end (16 µs → 12 µs). — [OLCF CUDA 10 highlights (PDF)](https://www.olcf.ornl.gov/wp-content/uploads/2019/03/CUDA10_olcf_concall_march.pdf)
- Independent NAS-benchmark study (RTX 2080, RTX 4070 Ti, Quadro RTX 8000, A100 80GB): CUDA Graph gains were consistent only for many-short-kernel codes (CG avg ~3.3%, up to 4.13% on 4070 Ti; LU up to 11.87% on A100); algorithms with short absolute runtimes (MG) showed *negative* gains. — [ICCS 2025 (PDF)](https://www.iccs-meeting.org/archive/iccs2025/papers/159060121.pdf)
- CUDA Graph limitations: parameters frozen at capture (pointers fixed but pointed-to data mutable), harder to debug, only pure GPU ops capturable, and the instantiated graph consumes GPU memory. — [susun blog](https://susun-blog.com/blog/pegainfer-3-cuda-graph/)

### Inferences
- For the paper's fusion claims: at ~5–6 µs/launch, fusing a 2-µs epilogue kernel into a GEMM saves launch overhead but the *larger* and more defensible win is eliminating the intermediate tensor's write+read (memory traffic). Fusion that only saves a launch on already-large kernels is a weak result; the honest framing is "launch-bound for small/irregular shapes, memory-bound for bandwidth-limited epilogues."
- A measured decision rule is feasible on one GPU: time the unfused chain vs its sum-of-kernels, and separately time a CUDA-graph-captured unfused chain. If (sum of kernels) ≈ (fused), fusion saved only launches; if fused < sum, memory traffic was saved.
- CUDA graphs are a cheap, high-credibility control experiment (mature, PyTorch/TorchInductor supports capture) that lets the paper separate launch overhead from the fusion benefit.

### Gaps
- No source found giving launch-overhead crossover thresholds specifically for GEMM+epilogue chains on Ada RTX (the numbers above are for V100/3060/5070 Ti and generic kernels).
- Quantified interaction of *CUDA graphs with Triton* persistent kernels (does graph capture across a persistent kernel plus epilogue help?) not found.

## Q5. Precision / tensor-core issues for FP32 (TF32, FP32 emulation, accumulation) and interaction with fusion/correctness

### Takeaway
On RTX, FP32 tensor-core acceleration means TF32 (1 instruction, ~10-bit mantissa) or 3xTF32 emulation (~FP32 accuracy at ~1/3 tensor throughput); 3xTF32 is the accuracy-preserving option but on GeForce parts its throughput may not beat the very high SIMT FP32 rate, so "tensor-core FP32" is not a guaranteed win on consumer Ampere/Ada. Blackwell's BF16x9 emulation is the newest SOTA but is gated on Blackwell-only scaled-MMA hardware.

### Cited Findings
- 3xTF32 trick: `a×b = (a_big+a_small)(b_big+b_small) ≈ a_big·b_big + a_big·b_small + a_small·b_big`; big/small are TF32 truncations. Produces FP32-matching accuracy at ~2× CUDA-core throughput in CUTLASS. — [CUTLASS example 27](https://github.com/NVIDIA/cutlass/blob/main/examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu); [CUTLASS discussion #385](https://github.com/NVIDIA/cutlass/discussions/385)
- Accuracy caveat: "3xTF32 is not perfect, as accuracy is based on the size of K. If K is small (less than 256) the accuracy is less than FP32. As K increases, the accuracy becomes much better than FP32 relative to FP64." Theoretical TF32 peak (A100) 156 TOPS → 3xTF32 ~52 TOPS; ~48 measured. — [CUTLASS discussion #385](https://github.com/NVIDIA/cutlass/discussions/385)
- RTX caveat (measured, RTX 3070): 3xTF32 ≈ 6825 GFLOP/s vs FP32 error 1.15e-6, 3xTF32 error 3.8e-7, 1xTF32 error 2.6e-4; community conclusion: "there is no point running TF32x3 on Geforce cards" because GA102 FP32 SIMT throughput is high (24 TFLOPS was well beyond FP32 theoretical peak on A100 in the same thread). — [CUTLASS discussion #390](https://github.com/NVIDIA/cutlass/discussions/390)
- Triton implemented the 3xTF32 trick (PR #3234): on an A100, `float32` matmul with `use_tf32=False` improved from ~18.4 to ~34.5 "TFLOP/s" at 4096³ (~85% speedup on large sizes), reaching ~1/3 of TF32 throughput. — [Triton PR #3234](https://github.com/openai/triton/pull/3234)
- Triton exposes `input_precision` / `allow_tf32` on `tl.dot` and an `out_dtype`/`max_num_imprecise_acc` family for accumulation/output precision (from PR discussion). — [Triton PR #3234](https://github.com/openai/triton/pull/3234)
- Higher-accuracy Tensor Core emulation paper: using FP16 (3×) or TF32 (3×) correction yields 51 TFLOP/s (FP16 TCs) and 33 TFLOP/s (TF32 TCs) on A100, 49%/63% of the respective 1/3-theoretical limits, matching cuBLAS SGEMM accuracy; but on RTX 3090 the 3xTF32 theoretical ceiling (71/3 ≈ 23.7 TFLOP/s) is *below* FP32 (35.58 TFLOP/s), so it cannot win there. — [arXiv:2203.03341](https://arxiv.org/html/2203.03341v3)
- Blackwell BF16x9 FP32 emulation (cuBLAS, CUDA 12.9+/13.0): represent each FP32 as three scaled BF16 values, 9 BF16 tensor products accumulated in FP32; up to ~3× vs native FP32 on B200, ~40% better GFLOPS/W for matrices ≥2048; *requires Blackwell `tcgen05.mma` hardware accumulator scaling*, whose absence in software scaling is projected to idle tensor cores ~40% of the time. — [NVIDIA cuBLAS FP-emulation blog](https://developer.nvidia.com/blog/unlocking-tensor-core-performance-with-floating-point-emulation-in-cublas/); [arXiv:2605.16617 (BF16x9)](https://arxiv.org/html/2605.16617v1)
- FP64 emulation via INT8/Ozaki schemes is coming to Ampere/Ada/Hopper/Blackwell; EmuGEMM fuses all p(p+1)/2 INT8 products into one kernel to cut global-memory traffic from O(p²) to O(p). — [CERN talk PDF](https://indico.cern.ch/event/1538409/contributions/6521976/attachments/3096181/5485165/cern-talk.pdf); [EmuGEMM, arXiv:2606.25453](https://arxiv.org/html/2606.25453)

### Inferences
- On consumer RTX, the honest FP32 story is: (a) default true IEEE FP32 accumulation for correctness claims; (b) optionally offer TF32/3xTF32 as a *documented, separately-benchmarked* precision mode; (c) do not claim tensor-core FP32 is faster on GeForce without measuring, because the SIMT FP32 rate is unusually high on consumer parts and 3xTF32's 1/3 ceiling may lose.
- Emulation and fusion compound: every emulation scheme multiplies the number of GEMM "slices," and the fusion win (load each slice once, fuse the reduction) is exactly the mechanism EmuGEMM exploits. This is a natural novel angle for the project (see Q6).
- Correctness claims must pin accumulation order and expose the error metric vs FP64; split-K/Stream-K (Q1) makes results order-dependent.

### Gaps
- No source found benchmarking 3xTF32 or BF16x9 *specifically on RTX 40-series (Ada)*; Ada's TF32 tensor throughput vs FP32 SIMT ratio was not located.
- No source found on whether Triton currently emits a BF16x9 / 3xBF16 path for FP32 `tl.dot` (only the 3xTF32 PR was found; its merge state in current mainline is unverified).

## Q6. Novel, unexplored combinations: shape-aware persistent Stream-K + fused epilogue, fusion-aware tile ordering, epilogue-aware split-K reduction

### Takeaway
The literature and shipped code treat GEMM scheduling (Stream-K/split-K/persistence) and epilogue fusion as largely separate concerns. The clearly unexplored combinations are: (1) Stream-K/persistent scheduling *co-designed* with the fused epilogue, (2) tile ordering aware of which epilogue operands can be reused in L2, and (3) reductions in split-K/Stream-K that fuse the price of the epilogue into the partial-tile reduction (valid for linear epilogues, restructured for nonlinear ones). All are implementable in pure Triton within weeks on a single RTX.

### Cited Findings (feasibility anchors only — the combinations themselves are inferences)
- Persistent kernels in Triton support user-defined tile distribution, enabling L2/locality-driven order beyond spatial swizzling. — [Yunsheng Ni blog](https://niyunsheng.github.io/triton-gemm-tiling-tma/)
- tritonBLAS's Stream-K kernel already threads a `BIAS` epilogue and a 4-quadrant partial-tile aggregation with spin-locks — evidence the fused-epilogue + Stream-K machinery is compatible, just not co-designed. — [tritonBLAS streamk_matmul source](https://github.com/ROCm/tritonBLAS/blob/f9ce75408bbeef091a7a47c156e15629f4670595/include/tritonblas/kernels/streamk_gemm.py)
- CUTLASS persistent scheduler exposes `raster_order` and `max_swizzle_size`, but the swizzle objective is generic data reuse, not epilogue-operand reuse. — [Colfax Research CUTLASS tutorial](https://research.colfax-intl.com/cutlass-tutorial-persistent-kernels-and-stream-k/)
- EmuGEMM demonstrates that fusing multiple GEMM slices to eliminate redundant global-memory round-trips is a large win (O(p²)→O(p) loads), i.e., fusion across the reduction dimension is real. — [EmuGEMM, arXiv:2606.25453](https://arxiv.org/html/2606.25453)
- Predicted-L2-hit-rate models correlate poorly with measured GEMM throughput (Spearman ≈0.05), implying a shape-aware empirical autotuner is more reliable than an analytic ordering model. — [Lei Mao blog](https://leimao.github.io/blog/CUDA-Thread-Block-Swizzle/)

### Inferences
Ranked by (low effort / high impact first), with novelty and RTX feasibility:
1. **Shape-aware dispatch (persistent vs data-parallel vs split-K) for fused GEMM** — Low effort, high impact. Host-side heuristic keyed on (M,N,K) and wave count; single param to the same kernel. Directly addresses wave quantization; measurable. Novelty: medium (Stream-K known), but fused-epilogue co-design is where it is new.
2. **Fusion-aware tile ordering** — Low/medium effort. Reorder the persistent tile loop so that tiles sharing a fused-epilogue operand (e.g., the bias vector, or the second operand of a fused mul) are adjacent in time, maximizing L2 reuse of that operand. Novelty: high; no source found doing epilogue-aware swizzle. Risk: L2-hit predictions are unreliable — must be empirically autotuned.
3. **Epilogue-aware split-K / Stream-K reduction** — Medium effort. For linear epilogues (Add bias, scale/mul), push the epilogue onto partial tiles before reduction (avoids a second pass over the full tile); for nonlinear (ReLU/GELU), reduce first then apply (mathematically forced), and note that this makes fused-nonlinear split-K strictly less beneficial — a publishable characterization. Novelty: high; correctness constraints are clear and testable.
4. **Joint autotune over (BLOCK_M, BLOCK_N, BLOCK_K, num_stages) with fusion type** — Low/medium. Fused epilogues trade registers vs pipeline depth (ROCm guidance: num_stages=1 for compute-bound fused GEMM), so the optimal tile explicitly depends on which epilogue is fused. Novelty: medium; practically valuable and trivially measurable.
5. **Accumulator/SMEM reuse across persistent tiles** — Medium/high effort, medium impact. Persistent kernels can, in principle, reuse a shared-memory operand tile across consecutive output tiles that share the same A or B panel ("persistent shared memory" benefit noted in the Triton deep-dive blog). Novelty: medium.

### Gaps
- No source found that co-designs Stream-K/split-K with a *nonlinear* fused epilogue; whether there is prior art in CUTLASS's EVT (epilogue visitor) is unverified (CUTLASS EVT not surveyed here).
- No source found on epilogue-operand-aware tile swizzling (this appears to be genuinely open).
- Effort estimates are the author's judgment, not measured.

## Q7. What can be measured on one RTX GPU with credible rigor, and common benchmarking pitfalls

### Takeaway
A single RTX GPU supports rigorous kernel-level analysis with Nsight Compute (Speed-of-Light, roofline, occupancy, warp stalls, tensor-pipe utilization) plus CUDA-event/nsys timing. Credibility depends on controlling clocks/power, flushing caches, separating launch overhead from compute, and reporting an error metric against FP64 — all of which mirror the controlled methodology in the Stream-K paper.

### Cited Findings
- Nsight Compute pre-defined sets: `default` (LaunchStats, Occupancy, SpeedOfLight, ~35 metrics), `detailed` (~157), `full` (~162); sections include SpeedOfLight (compute/memory % of peak), ComputeWorkloadAnalysis, MemoryWorkloadAnalysis, Occupancy, SchedulerStats, SourceCounters, WarpStateStats, and roofline charts (including single/half/double and *tensor* roofline). — [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/); [VHPS tutorial (PDF)](https://www.vi-hps.org/cms/upload/material/tw41/Nsight_Compute.pdf)
- Reading SOL: high SM + low Mem = compute-bound (good for GEMM); low SM + high Mem = memory-bound (expected for elementwise); low SM + low Mem = neither saturated (look at occupancy/stalls) — the quadrant with the biggest gains. — [Nsight Compute mastery (tutorial)](https://zinlab.github.io/tutorials/nsight-compute-mastery.html)
- Occupancy is limited by registers/thread, shared memory/block, and block size; it is a diagnostic for latency-sensitive kernels, *not* a universal target — a compute-bound tensor GEMM can hit ~85% of peak at ~50% occupancy. — [Nsight Compute mastery](https://zinlab.github.io/tutorials/nsight-compute-mastery.html)
- Roofline in Nsight Compute can be hierarchical (L1/L2/DRAM ceilings) to identify which memory level is the limiter; enabled via the `roofline` section set. — [Nsight Compute docs](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html)
- Methodology to imitate (Stream-K): lock the power envelope (400 W) and SM clocks (1005 MHz) for measurement stability, and report utilization vs an idealized roofline across a large geometry corpus (32,824 shapes). — [Stream-K, arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- Launch overhead cannot be trusted from wall-clock alone; ncu/nsys attributes host vs device time (`launch__*` metrics are per-launch and need no replay), and `--cuda-graph-trace=node` is needed to see kernels inside a graph. — [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/); [susun blog](https://susun-blog.com/blog/pegainfer-3-cuda-graph/)
- Empirical counter-example to analytic optimization: predicted L2 hit rate barely correlated with measured TFLOPS (Spearman 0.045/0.064), and column-major order was much slower at equal predicted hit rate — a caution against optimizing on a model instead of measuring. — [Lei Mao blog](https://leimao.github.io/blog/CUDA-Thread-Block-Swizzle/)

### Inferences
- Credible measurement plan for the paper: (1) lock clocks/power or report clock states; (2) warm up and flush L2 between iterations (or use a large-enough working set) to avoid cache-artifact wins; (3) report CUDA-event kernel time *and* end-to-end wall time, and run an unfused chain plus a CUDA-graph-captured variant to separate launch from traffic; (4) use ncu SOL/tensor-roofline + DRAM bytes to *explain* the speedup (memory-bound vs compute-bound); (5) report max relative error / L2 error vs FP64 for every precision mode; (6) sweep a geometry corpus, not one shape, and report consistency (the Stream-K paper's strongest evidence is its breadth).
- The biggest credibility risk is claiming a fusion win that is actually a caching or launch-overhead artifact; the controls above neutralize it.

### Gaps
- No source found giving RTX-specific roofline peak numbers (to compare achieved % against) for Ampere/Ada FP32/TF32; these must be derived from the device datasheet + clock state.
- No source found on the correct/fair way to flush L2 in Triton/PyTorch benchmarks specifically (common practice exists, but a citable primary source was not located).
- `sm__inst_executed_pipe_tensor` utilization semantics on consumer RTX (which support TF32 but report tensor-pipe differently) were not confirmed from a primary source.
