# Novel Kernel Fusion & Scheduling Directions for a Small Shape-Aware Triton Compiler

Scope note for the report writer: this note is written for the CS152 project
"Optimizing Matrix Computations Through GPU Kernel Fusion" — a Python lazy
Tensor DSL → DAG IR → shape-aware fusion/tiling → Triton codegen compiler,
targeting FP32, static dense shapes, one NVIDIA RTX GPU, ops
MatMul/Add/Mul/ReLU/GELU. Every finding is tagged **[SHIPPED]**, **[RESEARCH]**,
or **[OPEN]** so the writer can separate (a) production behavior, (b) recent
research, (c) unsolved space. Effort/speedup ranks in the last section are
my inferences unless a source is attached.

Bottom line up front: GEMM + bias + ReLU/GELU epilogue fusion is **not novel** —
it is the default in cuBLASLt/CUTLASS/Inductor. The project's defensible novelty
must come from *when* to fuse and *how to tile*, expressed as a cheap analytical
shape-aware policy, and/or from the fusion decisions production compilers still
leave on the table (split-K × epilogue, horizontal GEMM fusion, reduction
epilogues).

---

## Q1. How do production compilers decide what to fuse (vertical/epilogue, horizontal, reduction, multi-output, prologue) — documented heuristics and limits?

### Takeaway
All the major compilers use **cheap local rules plus a cost model/autotuner**
rather than a global optimum: TVM uses a fixed pattern-kind lattice, Inductor
uses a scheduler with `can_fuse` heuristics plus benchmarking in
`max-autotune`, and XLA is mid-refactor from static `ShouldFuse` rules toward a
"Global Cost Model." GEMM epilogue fusion is generally **shipped but gated**
(max-autotune / templates only in Inductor; cuBLASLt/CUTLASS EVT in libraries).
Reduction fusion and horizontal fusion of two matmuls remain the weakest spots
in production compilers.

### Cited Findings

**PyTorch / TorchInductor**
- Fusion happens entirely in the Inductor scheduler; both horizontal and
  vertical fusion are supported for pointwise and reduction ops "when the shapes
  are compatible," for the Triton, C++, Halide and Metal backends. Profitability
  is governed by tunable heuristics (`aggressive_fusion`,
  `tiling_prevents_pointwise_fusion`, `tiling_prevents_reduction_fusion`,
  `score_fusion_memory_threshold`) explicitly described as "not needed for
  correctness" — i.e., best-effort heuristics. — [PyTorch dev-discuss, Sep 2025](https://dev-discuss.pytorch.org/t/disabling-codegen-specific-fusions-in-torchinductor-for-per-op-kernel-generation/3226)
- **Epilogue fusion for matmul/conv is only enabled in `max-autotune` mode** when
  a Triton/CUTLASS template is selected; **prologue fusion** exists only for some
  quantization cases. Horizontal fusion of matmuls is explicitly a *pending
  roadmap item* ("Explicit API for horizontal fusion, foreach_map, that includes
  grouped gemm"). — [PyTorch dev-discuss, Dec 2025](https://dev-discuss.pytorch.org/t/question-regarding-horizontal-fusion/3275)
- Vertical vs horizontal fusion are decided per node pair by
  `Scheduler.can_fuse(node1, node2)` (dependencies, shapes, etc.), and Inductor
  also tries the **reverse** pair `can_fuse(node2, node1)` for
  "epilogue fusions are order dependent." — [PyTorch dev-discuss](https://dev-discuss.pytorch.org/t/reverse-fusion-of-node-pairs-in-scheduler/2153)
- Recompute-vs-materialize: an *unrealized* Inductor buffer is inlined into its
  consumer and "possibly recomput[ed] it in multiple consumers"; it is never
  allocated or computed on its own. This is the recompute/materialization knob,
  controlled by `buffer.realize()`. — [PyTorch dev-discuss, May 2024](https://dev-discuss.pytorch.org/t/different-points-at-which-fusion-occurs/2099)
- Config defaults: `epilogue_fusion = True`, `prologue_fusion =
  prologue_fusion_enabled()`, `epilogue_fusion_first = False`,
  `benchmark_epilogue_fusion = True`, `max_epilogue_benchmarked_choices = 1`.
  — [torch/_inductor/config.py (v2.13.0)](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/_inductor/config.py)
- GEMM autotuning carries forward the top-N candidate GEMMs (`MultiTemplate`)
  and **benchmarks the fused epilogue variant against the unfused GEMM + separate
  pointwise kernel** during scheduling; final kernel selection is deferred until
  after fusion passes. — [PyTorch blog: CuteDSL backend](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- CUTLASS C++ epilogue fusion uses the Epilogue Visitor Tree (EVT), but "nvcc
  compile cost per variant limits the number of configurations that can be
  practically evaluated." — [PyTorch blog: CuteDSL backend](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- `max-autotune` mode "leverages Triton based matrix multiplications and
  convolutions"; `epilogue_fusion` "requires max_autotune to also be set."
  — [torch.compile docs, PyTorch 2.3](https://docs.pytorch.org/docs/2.3/generated/torch.compile.html)
- Inductor CPU GEMM templates cover "FP32, BF16, FP16, and INT8, with epilogue
  fusions"; "N and K are assumed to be static." — [PyTorch dev-discuss: max-autotune on CPU](https://dev-discuss.pytorch.org/t/torchinductor-update-8-max-autotune-support-on-cpu-with-gemm-template/2439)
- Release notes list NVGEMM (CuTeDSL/CUTLASS) bringing "epilogue fusion ... and
  **grouped-reduction epilogues** autotuned alongside Triton and ATen."
  — [PyTorch releases page](https://github.com/pytorch/pytorch/releases)
- Documented production failure mode of conservative heuristics:
  `MixOrderReduction.can_fuse()` rejects profitable fusion at common shapes;
  measured `[4096,8192]` 3 kernels → 2 kernels **1.63×**, and `[8192,8192]`
  3 → 2 kernels **1.37×** (30% → 42% SOL) when split-reduction is disabled.
  — [PyTorch issue #185534, May 2026](https://github.com/pytorch/pytorch/issues/185534)

**Triton**
- Triton is a **tile-level language/compiler**, not an inter-operator fusion
  engine: the developer encodes the fused computation inside the kernel program;
  Triton's job is tile-level optimization (prefetch/pipelining, shared-memory
  allocation and synchronization, coalescing). Fusion across operators is an
  upper-layer responsibility. — [Triton, MAPL 2019](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)
- Triton's own matmul autotuner searches `BLOCK_M/N/K`, `num_stages ∈ {2,3,4,5,6}`,
  `num_warps`, `GROUP_SIZE_M=8`, and **split-K ∈ {2,4,8,16}** with
  `init_to_zero("C")`; it prunes with an analytical `early_config_prune` +
  `estimate_matmul_time` and keeps top 10. — [triton-lang/kernels/matmul.py](https://github.com/triton-lang/kernels/blob/main/kernels/matmul.py)
- Persistent matmul uses `EPILOGUE_SUBTILE` to shrink epilogue shared-memory use
  "so we can instead use that memory to increase our stage count," i.e. the
  epilogue's smem cost trades directly against pipelining depth. Descriptors get
  `block_shape = [BLOCK_M, BLOCK_N//2]` when subtiling. — [Triton tutorial 09](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)
- Grouped/persistent GEMM: fixed grid = #SMs (132 on H100), on-device static
  scheduling, avoids "wave quantization"; Triton beats cuBLAS on some grouped
  shapes (e.g. N=128: 0.0123 ms vs 0.0225 ms). — [Triton tutorial 08](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)
- CUDA Tile IR backend treats `num_stages` as a **cost hint, not a strict
  directive**; recommends starting occupancy 1–2 for GEMM and tuning tile dims
  against register pressure. — [Triton-to-tile-IR PerfTuningTips](https://github.com/triton-lang/Triton-to-tile-IR/blob/main/third_party/tileir/PerformanceTuningTips.md)

**XLA (OpenXLA)**
- GPU fusion pipeline (in order): `VariadicOpSplitter`, `SortIotaFusion`,
  optional `ConvFusionRewriter`, **`PriorityFusion` (cost-model driven)**,
  `HloCSE`, **`MultiOutputFusion`**, `HloDCE`. — [xla/service/gpu/fusion_pipeline.cc](https://github.com/openxla/xla/blob/main/xla/service/gpu/fusion_pipeline.cc)
- `PriorityFusion` is based on `GpuHloCostAnalysis`; RFC (May 2024) states the
  XLA:GPU team is refactoring "to base more decisions on the **Global Cost
  Model** instead of heuristics." — [XLA RFC #6407](https://github.com/openxla/xla/discussions/6407)
- Fusion-merger condition: merging a fusion into its users must not increase
  bytes transferred, and a producer is fused **only if fusible with all its
  consumers** (all-or-nothing). — [Operator Fusion in XLA, arXiv:2301.13062](https://arxiv.org/html/2301.13062v1)
- Multi-output fusion has two flavors — sibling (higher priority) and
  producer-consumer — and XLA "will select the one that can give more fusion
  opportunities for later fusion optimizations." — [Operator Fusion in XLA, arXiv:2301.13062](https://arxiv.org/html/2301.13062v1)
- Horizontal fusion "reduc[es] kernel launch overhead while increasing kernel
  launch dims"; heuristic = only fuse instructions whose outputs are *all*
  consumed by the same instruction. It explicitly notes naive horizontal fusion
  "may not be profitable due to control divergence and ... uncoalesced memory
  accesses." Different-shaped kernels can be fused via reshape + input fusion.
  — [XLA horizontal_loop_fusion.h](https://chromium.googlesource.com/external/github.com/tensorflow/tensorflow/+/285f3989d3c1912769145fde65c882cf0818c464/third_party/xla/xla/service/gpu/horizontal_loop_fusion.h)
- **DotMerger**: "merges dots that are too small to achieve good occupancy with
  other dots ... when the size of their inputs+output is within the threshold"
  (`xla_gpu_dot_merger_threshold_mb`) — i.e. horizontal small-GEMM fusion **is
  shipped in XLA**. Flags also expose `xla_gpu_experimental_gemm_fusion_v2`
  (Triton fusions, tile sizes assigned automatically),
  `xla_gpu_experimental_enable_same_shape_multi_output_fusion`, and forced
  `split_k`. — [xla/xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto)

**TVM / Ansor**
- Canonical four-way taxonomy: **injective, reduction, complex-out-fusible,
  opaque**. Injectives fuse with injectives; a reduction fuses *input*
  injectives (e.g. scale+sum); complex-out-fusible ops (conv2d, matmul) fuse
  elementwise *after* their output; opaque ops (sort) never fuse. — [TVM, OSDI 2018, §5.1](https://www.usenix.org/system/files/osdi18-chen.pdf)
- Relax implementation details: pattern lattice `kElemWise < kBroadcast <
  kInjective < kCommReduce < kOutEWiseFusable < kTuple/kOpaque`; merge via
  `CombinePattern(lhs,rhs)=max(lhs,rhs)`; **reductions never initiate fusion
  (sinks only)**; opaque ops are barriers; a fused group is capped at
  `kMaxFusedOps=256`; matmul+dense is `kOutEWiseFusable` so `matmul+bias+relu`
  becomes one kernel. — [Apache TVM: Operator Fusion](https://tvm.apache.org/docs/arch/fusion.html)
- Ansor partitions the DAG using Relay's fusion, then generates sketches with
  derivation rules; rule 4 is "Multi-level Tiling with Fusion" applied when
  `HasDataReuse(S,i) ∧ HasFusibleConsumer(S,i)`. Ansor reports up to 3.8× and
  matches AutoTVM with 10× less search time. — [Ansor, OSDI 2020](https://www.usenix.org/system/files/osdi20-zheng.pdf)

**CUTLASS / cuBLASLt**
- The epilogue is a distinct phase: threads exchange data through shared memory,
  then cooperatively write global memory with striped access; linear scaling,
  clamping, and custom elementwise fusions happen there. — [CUTLASS efficient_gemm docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)
- **Register-pressure/occupancy limit is documented**: "accumulator elements
  typically occupy at least half a thread's total register budget. Consequently,
  occupancy ... is relatively low," limiting latency hiding; mitigated by
  software-pipelined double buffering. — [CUTLASS efficient_gemm docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)
- **Split-K requires two kernels**: "parallel reduction splitK ... requires the
  execution of 2 kernels: partitionedK GEMM, and batched reduction." Motivated by
  small problems with too few threadblocks. — [CUTLASS efficient_gemm docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)
- **Layout constraint**: CUTLASS implements only an efficient *row-major*
  epilogue; to get a column-major output it transposes and swaps A and B
  (`A·B = C ⇒ Bᵀ·Aᵀ = Cᵀ`). — [CUTLASS GEMM API docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/gemm_api.html)
- Modern epilogue fusion is a first-class API (EVT): per-row/column bias,
  auxiliary I/O, block-scale factors, TMA warp-specialized epilogues. — [CUTLASS custom epilogue fusions](https://docs.nvidia.com/cutlass/4.6.2/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html)

**Halide**
- Not directly retrieved (see Gaps). Ansor's paper references the Halide
  auto-scheduler as an example of an "aggressive early pruning" search strategy
  that "only cover[s] a limited search space heuristically," in contrast to
  Ansor's sketch+annotation. — [Ansor, OSDI 2020](https://www.usenix.org/system/files/osdi20-zheng.pdf)

### Inferences
- The project's planned `MATMUL → ADD → ReLU` fusion is exactly the
  `kOutEWiseFusable` rule from TVM OSDI 2018 and is shipped in Inductor
  max-autotune, cuBLASLt epilogues, and CUTLASS EVT. It cannot be the paper's
  novel contribution.
- Every production system decides fusion with **local rules + optional
  per-kernel benchmarking**, and XLA/Inductor are visibly moving toward cost
  models — which is where a small compiler's shape-aware policy can sit.
- The gaps that are *shipped nowhere or only partially*: (i) horizontal fusion of
  two *matmuls* in Inductor (roadmap only), (ii) fusing reductions that follow a
  matmul in a template (Inductor planned grouped-reduction epilogues only),
  (iii) a cheap *analytical* fusion-decision model rather than empirical
  benchmarking.

### Gaps
- No primary Halide auto-scheduler source retrieved; its inline/store fusion
  cost model (Adams et al. 2019) should be cited from the Halide repository or
  paper directly.
- XLA's exact GEMM+epilogue fusion path (cuBLASLt epilogue vs Triton emitter)
  was not pinned to a primary doc; `xla_gpu_experimental_gemm_fusion_v2` exists
  but the precise heuristics are not documented publicly.
- cuBLASLt's `CUBLASLT_EPILOGUE_*` enum was not retrieved as a primary source
  (inferred to exist from CUTLASS/Inductor behavior).

---

## Q2. Current limits of GEMM + epilogue fusion (layout, register pressure, occupancy, recompute vs materialization, split-K interaction)

### Takeaway
The binding constraints on GEMM+epilogue fusion are **register/smem budget and
occupancy** (accumulators already consume ~half the register file), **epilogue
smem competing with pipeline depth** (`EPILOGUE_SUBTILE`), **layout/polarity
constraints** (efficient row-major epilogue), and **split-K**, which forces a
second kernel and therefore forbids (or defers) elementwise epilogue fusion.

### Cited Findings
- Accumulator register tile occupies "at least half a thread's total register
  budget," lowering occupancy and latency hiding. Adding epilogue work increases
  live registers further. — [CUTLASS efficient_gemm docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)
- Epilogue shared-memory footprint trades against pipelining: `EPILOGUE_SUBTILE`
  halves the store block so the freed smem "increase[s] our stage count."
  — [Triton tutorial 09](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)
- Split-K is inherently a **two-kernel** strategy (partial GEMM + batched
  reduction); epilogue fusion cannot naively happen before the reduction because
  elementwise ops do not commute with the K-sum. — [CUTLASS efficient_gemm docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)
- Inductor sidesteps the register/pipeline tradeoff by **benchmarking**: it
  compares "best template + epilogue" against "best template + separate epilogue
  kernel" (`benchmark_epilogue_fusion`, default on) and keeps the faster.
  — [torch/_inductor/config.py (v2.13.0)](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/_inductor/config.py)
- Epilogue polarity/layout: a column-major GEMM uses transposed/swapped operands
  to keep the epilogue efficient (row-major). — [CUTLASS GEMM API docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/gemm_api.html)
- Recompute vs materialization: Inductor inlines unrealized buffers, recomputing
  them in each consumer, rather than materializing. This is free for cheap
  pointwise ops but would be prohibitive for a GEMM output. — [PyTorch dev-discuss, May 2024](https://dev-discuss.pytorch.org/t/different-points-at-which-fusion-occurs/2099)
- Fusion can hurt when it forces extra allocation/indexing: XLA's horizontal
  fusion adds reshape/copy machinery and warns about control divergence and
  uncoalesced accesses. — [XLA horizontal_loop_fusion.h](https://chromium.googlesource.com/external/github.com/tensorflow/tensorflow/+/285f3989d3c1912769145fde65c882cf0818c464/third_party/xla/xla/service/gpu/horizontal_loop_fusion.h)
- Broader framing: fusion "increases register/shmem use per thread/block;
  over-fusion can lead to register spilling or decreased [occupancy]."
  — [Emergent Mind: CUDA Kernel Fusion, Nov 2025](https://www.emergentmind.com/topics/cuda-kernel-fusion) (secondary source; treat as corroborating, not primary)

### Inferences
- For the project's target (FP32 GEMM + bias/relu/gelu on one RTX), the practical
  fusion decision reduces to: does the epilogue's extra register/smem cost drop
  occupancy enough to lose more than the saved DRAM round-trip of the
  intermediate? That is a shape-dependent question (width of N, K-depth,
  tile size) and is exactly what a small cost model can answer.
- Split-K and epilogue fusion are in *tension*; a defensible contribution is a
  rule for **where** to place the elementwise epilogue when split-K is chosen
  (before the split reduction vs. in the fixup kernel vs. reject split-K).

### Gaps
- No primary source giving a *quantitative* register-count ceiling for a
  GEMM+epilogue fusion on Ada/Ampere RTX; must be measured on the target GPU.
- No source quantifying the recompute-vs-materialize crossover for pointwise
  fan-out in Inductor's terms (bytes vs flops threshold).

---

## Q3. Recent (2023–2026) research on fusion/scheduling: what is still unsolved, especially for static shapes and small/medium matrices?

### Takeaway
The last three years attacked three frontiers production compilers do not cover:
**joint algebraic+schedule superoptimization** (Mirage), **fusion of dependent
reductions via algebraic repair** (Neptune), and **load-balancing / quantization
of GEMM work** (Stream-K, Stream-K++). Small/medium and skewed shapes remain
weak because of **wave quantization** and **fixed heuristics**, and no compiler
publishes a cheap analytical shape-aware fusion/tiling decision.

### Cited Findings
- **[RESEARCH] Mirage (OSDI '25)**: first multi-level superoptimizer; µGraphs
  unify kernel/thread-block/thread levels; discovers algebraic + schedule
  transforms + new kernels; up to **3.3×** over existing optimizers; for GQA it
  fuses two matmuls **in parallel within one block graph** plus SiLU/Mul
  post-processing, yielding **1.5× (A100)** and **2.7–3.3× (H100)**.
  — [USENIX OSDI '25](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi), [arXiv:2405.05751](https://arxiv.org/abs/2405.05751)
- **[RESEARCH] Hidet (ASPLOS '23)**: "post-scheduling fusion" fuses a scheduled
  operator with surrounding ops automatically; **1.48× max (1.22× avg)** over
  ONNX Runtime/TVM, and **11–20× less tuning cost**. — [Hidet, ASPLOS '23](https://arxiv.org/pdf/2210.09603)
- **[RESEARCH] AStitch (ASPLOS '22)**: four operator-stitching schemes, two-level
  data reuse across registers/smem/global, task packing/splitting for irregular
  shapes; **1.84× average over XLA** on five production workloads.
  — [AStitch PDF](https://jamesthez.github.io/files/astitch-asplos22.pdf)
- **[RESEARCH] Stream-K (PPoPP '23)**: work-centric GEMM decomposition partitions
  the aggregate K-iterations evenly across SMs; **up to 14× vs CUTLASS
  data-parallel**, **6.7× vs cuBLAS** across 32,824 shapes, from a **single tile
  size**; for strong-scaling (small m·n, large k) **5.63×/14.7×**.
  — [arXiv:2301.03598](https://arxiv.org/abs/2301.03598)
- **[RESEARCH] Stream-K++ (2025)**: adds 4 schedule policies (7 total) and
  adaptive kernel selection; notes plain Stream-K/atomics "fail[s] to hide the
  latencies of atomic adds to the output." — [arXiv:2408.11417](https://arxiv.org/pdf/2408.11417)
- **[RESEARCH] Neptune (PLDI '26)**: fuses sequences of reductions with
  loop-carried dependencies by breaking dependencies and adding algebraic
  "repair terms"; TVM/Triton/XLA **cannot** fuse these. Lowest-latency kernel in
  **284/320** configurations; **1.35× geomean** over the next best, up to
  **2.65× (NVIDIA)** and 3.32× (AMD). — [arXiv:2510.08726](https://arxiv.org/abs/2510.08726), [PLDI'26 PDF](https://misailo.cs.illinois.edu/papers/neptune-pldi26.pdf)
- **[RESEARCH] tritonBLAS (Dec 2025)**: a **deterministic, zero-autotuning
  analytical** selector for Triton GEMM parameters, using cache hierarchy and
  code/data placement; cost O(P) vs autotune O(P·M·N·K). This is the closest
  prior art to "shape-aware tile selection without autotuning."
  — [arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
- **[RESEARCH] KernelBench (ICML '25)**: 250 tasks; frontier LLMs match the
  PyTorch baseline in **<20%** of cases; models are strongest on **Level 2
  (fusion patterns)**. — [PMLR v267](https://proceedings.mlr.press/v267/ouyang25a.html), [arXiv:2502.10517](https://arxiv.org/abs/2502.10517)
- **[RESEARCH] KernelBench-Verified (2026, Meta)**: under verified evaluation, no
  frontier model achieves average speedup > 1× over a PyTorch **TF32** baseline
  on H200 — useful to calibrate claims against TF32, not eager FP32.
  — [arXiv:2607.16241 PDF](https://pdfs.assets.alphaxiv.org/2607.16241v1.pdf)
- **[RESEARCH] Event Tensor (MLSys '26)**: compiler abstraction for dynamic
  megakernels; notes an unfused cuBLAS+NCCL baseline "is sometimes competitive,"
  underscoring how hard fusion wins can be. — [MLSys 2026](https://mlsys.org/virtual/2026/papers.html)
- **[RESEARCH] Helion (PyTorch, 2025–26)**: Python DSL compiling to Triton with
  aggressive autotuning (~1520 configs in ~586 s); on B200 geomean **3.27×** over
  eager, **1.21× over torch.compile (max-autotune)**, 1.85× over hand-written
  Triton. — [PyTorch Helion blog](https://pytorch.org/blog/helion/)
- **[SHIPPED] TorchInductor MoE grouped GEMM**: persistent, cache-aware Triton
  grouped GEMM, **1.42×–2.62×** over a manual PyTorch loop on H100 (DeepSeek v3).
  — [PyTorch blog, Aug 2025](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel)
- **[SHIPPED] cuDNN grouped GEMM (SM100)**: neutral unfused BF16 grouped GEMM
  with optional bias and static/dynamic tile scheduling. — [NVIDIA cuDNN docs](https://docs.nvidia.com/deeplearning/cudnn/v1.27.0/fe-oss-apis/gemm_fusions/grouped_gemm.html)
- **[RESEARCH, unverified] MAGSAT: "Memory-Access-Guided Fusion and Shape ..."**
  (ACM DOI 10.1145/3832810.3832874, 2026) appeared in a search for AStitch; could
  not retrieve the abstract (403). Directly on-topic ("fusion" + "shape") and
  should be chased by the writer. — [ACM listing](https://dl.acm.org/doi/10.1145/3832810.3832874)

### Unsolved / weakly-solved problems (synthesis)
- **Fusing dependent reductions** (attention-style) — only Neptune addresses it,
  and only for reduction chains. **[OPEN]**
- **Horizontal fusion of independent matmuls at compiler level** — shipped only
  as grouped-GEMM libraries/kernels; Inductor still lists it as roadmap. **[OPEN]**
- **Wave quantization / load balance for small & skewed GEMMs** — Stream-K solves
  it in CUTLASS but is not the default in Triton/Inductor, and plain atomic
  split-K has latency problems (Stream-K++). **[OPEN-ish]**
- **A cheap *analytical* fusion-and-tiling decision** (no autotune) — only
  tritonBLAS (tiles only, no fusion decision) is close. **[OPEN]**
- **Small/medium static shapes** are precisely where fixed heuristics misfire
  (Inductor issue #185534: 1.37–1.63× left on the table). **[OPEN]**

### Gaps
- No source giving a public, shape-resolved "fusion wins/loses" map for
  FP32 GEMM+activation on RTX-class GPUs. This is a plausible *empirical*
  contribution but currently unmeasured.
- MAGSAT contents unverified (403 paywall).

---

## Q4. Which techniques are practical to implement on a ~1–2k line Triton codegen compiler? Ranked by effort and expected speedup.

### Takeaway
Ranked by (impact × implementability) for two students in a few weeks: (1)
analytical shape-aware tile selection, (2) shape-aware **fusion-boundary**
decision (fuse vs split the GEMM epilogue), (3) a split-K-aware epilogue
placement rule, (4) persistent/StreamK-lite scheduling for skewed shapes,
(5) horizontal dual-GEMM sharing an operand, (6) prologue/layout fusion. Items
1–3 are cheapest and most likely to yield a measurable, clean story.

Ranks 1–6 and the effort/speedup labels below are **my inferences**, grounded in
the cited findings; they are not from a single source.

### Ranked list

| # | Technique | Effort (2 students, weeks) | Expected speedup | Prior art / status |
|---|-----------|---------------------------|------------------|--------------------|
| 1 | **Analytical shape-aware tile selection** (`BLOCK_M/N/K`, warps, stages) from a roofline+occupancy model; no autotune | **Low–Med** (0.5–1 wk) | Removes tail/wave waste on odd shapes; Inductor leaves 1.37–1.63× at some shapes ([#185534](https://github.com/pytorch/pytorch/issues/185534)) | [tritonBLAS arXiv:2512.04226](https://arxiv.org/html/2512.04226v1) does tiles-only analytically — cite as baseline |
| 2 | **Shape-aware fusion-boundary decision**: choose fused GEMM+epilogue vs GEMM + separate pointwise kernel per (M,N,K) via a cost model | **Med** (1–2 wk) | Recovers the DRAM round-trip when profitable; avoids occupancy loss when not | Inductor *benchmarks* this ([config.py](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/_inductor/config.py)); no published *model* |
| 3 | **Split-K-aware epilogue placement**: when split-K is chosen, apply elementwise epilogue after the partial-K reduction (fixup) instead of before | **Med** (1–2 wk) | Enables split-K for small m·n / large K without losing activation fusion | CUTLASS split-K is 2 kernels ([docs](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html)); Neptune does algebraic repair for reductions ([arXiv:2510.08726](https://arxiv.org/abs/2510.08726)) |
| 4 | **Persistent / StreamK-lite scheduling** for skewed shapes to fix wave quantization | **Med–High** (2–3 wk) | Large on pathological shapes (Stream-K up to 14× on tails, [arXiv:2301.03598](https://arxiv.org/abs/2301.03598)); near-zero average | Triton grouped/persistent tutorials exist ([08](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html)); Inductor has persistent templates |
| 5 | **Horizontal fusion of two GEMMs sharing an operand** (dual-GEMM, reuse A tile in smem/regs) | **High** (3+ wk) | Wins when K is large and memory-bound; parallels Mirage's fused parallel matmuls (1.5–3.3×, [arXiv:2405.05751](https://arxiv.org/abs/2405.05751)) | Grouped GEMM shipped in cuDNN/[PyTorch](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel); compiler-level auto-decision open |
| 6 | **Prologue/layout fusion** (fold transpose/broadcast/scale into GEMM loads) | **Med** | Avoids a separate layout kernel | Inductor: prologue fusion only for quantization ([dev-discuss](https://dev-discuss.pytorch.org/t/question-regarding-horizontal-fusion/3275)) |

Also cheap but **not novel** (do it as infrastructure, not contribution):
- GEMM + bias + ReLU/GELU epilogue fusion — shipped everywhere (TVM
  `kOutEWiseFusable`, [OSDI'18](https://www.usenix.org/system/files/osdi18-chen.pdf); Inductor
  max-autotune; CUTLASS EVT).
- Pointwise elementwise chain fusion into one kernel — shipped (TVM/Triton/Inductor).
- `GROUP_SIZE_M` L2 swizzle, `EPILOGUE_SUBTILE`, `num_stages` — shipped in Triton
  tutorials ([09](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html)).

### Inferences
- The FP32-on-RTX target is favorable for an *analytical* story: FP32 SIMT (or
  TF32 tensor) makes the roofline simple and the repertoire of tiles small, so a
  closed-form/table cost model is feasible within weeks.
- A 1–2k-line compiler can realistically do 1+2+3 (all "decide, don't discover")
  but should treat 4/5 as stretch goals.

### Gaps
- No measured numbers for *this* hardware/chip; all speedups above are from
  A100/H100/B200-class GPUs and must be re-measured on the RTX target.
- No public source states how much a purely-analytical tile+fusion model loses
  vs. autotune on FP32 RTX; that comparison itself is an experiment.

---

## Q5. What would count as a defensible novel contribution for a course/workshop paper?

### Takeaway
Defensible contributions are: (A) a **shape-aware analytical fusion+tiling cost
model** (jointly deciding fusion boundary and tile config, validated against
exhaustive autotune at O(P) rather than O(P·MNK) cost); (B) a **split-K ×
epilogue placement rule** with measured regime boundaries; or (C) a **negative /
regime-map evaluation** ("epilogue fusion wins only when N ≥ … on FP32 RTX"),
which is publishable when quantitative. A bare "we fused GEMM+bias+ReLU" is not.

### Cited Findings
- "Shape awareness" as an analytical (non-autotuned) selection is demonstrated
  for GEMM *tiles* by tritonBLAS ("deterministic, zero-autotuning selector",
  O(P) vs O(P·MNK)); it does **not** make fusion-boundary decisions, leaving that
  open. — [arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
- Fusion-boundary *decisions* are currently made by brute benchmarking in
  production (Inductor `benchmark_epilogue_fusion`), and its heuristics are
  demonstrably lossy (1.37–1.63× at common shapes). — [config.py](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/_inductor/config.py); [issue #185534](https://github.com/pytorch/pytorch/issues/185534)
- Joint reduction fusion is genuinely beyond Triton/TVM/OpenXLA (Neptune), so a
  *small* rule extending fusion across a GEMM's reduction/epilogue boundary would
  be at the frontier. — [arXiv:2510.08726](https://arxiv.org/abs/2510.08726)
- Mirage shows that fusing *parallel* matmuls plus post-processing in one block
  graph is a real win (1.5–3.3×), so a targeted "dual-GEMM" fusion rule is
  SOTA-adjacent. — [arXiv:2405.05751](https://arxiv.org/abs/2405.05751)
- Evaluation norms to meet: KernelBench Level 2 = fusion patterns is the standard
  stress test, and verified evaluation must beat a **TF32** PyTorch baseline, not
  eager FP32. — [PMLR v267](https://proceedings.mlr.press/v267/ouyang25a.html); [KernelBench-Verified](https://pdfs.assets.alphaxiv.org/2607.16241v1.pdf)

### Candidate contributions, ranked by defensibility
1. **[Best] Shape-aware analytical fusion+tile cost model.** Jointly select the
   fusion boundary (fuse vs split GEMM epilogue) and `BLOCK_M/N/K`/warps/stages
   from static shapes via a roofline + occupancy model; validate that it predicts
   the autotuner's choice within X% at O(P) cost. Novel because tritonBLAS does
   tiles-only analytically and Inductor does fusion empirically.
2. **[Strong] Split-K-aware epilogue placement rule.** Characterize when split-K
   helps (small m·n, large k) and where the elementwise epilogue must be placed
   (partial-K vs fixup); measure the regime map on the RTX. Fills the documented
   tension between split-K (2 kernels, CUTLASS) and epilogue fusion.
3. **[Solid] Quantitative regime-map / negative result.** A per-shape table of
   when FP32 GEMM+{bias,relu,gelu} fusion beats the unfused two-kernel path,
   with an explanation (occupancy vs DRAM bytes). Inductor leaves this
   heuristic; publishing the map is an evaluation insight.
4. **[Stretch] Horizontal dual-GEMM fusion** sharing an operand, auto-decided by
   the compiler (currently only shipped as manual grouped-GEMM/roadmap).

### Inferences
- The strongest framing for a course/workshop paper is: "production compilers
  decide fusion by heuristic or by benchmarking; we give a **cheap, static-shape
  analytical model** that decides both fusion and tiling, and we validate it on
  FP32 GEMM+activation workloads." That is a *new cost model* + *new evaluation
  insight*, both options the assignment explicitly allows.
- Beware overclaiming speedup vs cuBLAS/cuDNN; the honest comparison is vs an
  unfused Triton baseline and vs `torch.compile` defaults, with TF32 accounted
  for.

### Gaps
- No published baseline directly comparable to "shape-aware analytical
  fusion+tiling on FP32 RTX"; the writer should frame comparisons carefully and
  treat cuBLAS/cuDNN FP32 numbers as the upper reference only.
- Whether a simple analytic model beats coarse autotune at these shapes is
  untested in the literature — this is the actual research risk.

---

## Cross-cutting appendix: shipped vs research vs open (for the writer's tables)

| Capability | Status | Primary evidence |
|---|---|---|
| GEMM + bias/ReLU/GELU epilogue fusion | **SHIPPED** | TVM [OSDI'18](https://www.usenix.org/system/files/osdi18-chen.pdf); CUTLASS [EVT](https://docs.nvidia.com/cutlass/4.6.2/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html); Inductor [max-autotune](https://docs.pytorch.org/docs/2.3/generated/torch.compile.html) |
| Vertical pointwise fusion | **SHIPPED** | [TVM](https://tvm.apache.org/docs/arch/fusion.html); [Inductor](https://dev-discuss.pytorch.org/t/disabling-codegen-specific-fusions-in-torchinductor-for-per-op-kernel-generation/3226) |
| Multi-output / sibling + producer-consumer fusion | **SHIPPED** | [XLA](https://arxiv.org/html/2301.13062v1) |
| Horizontal fusion of elementwise/loop ops | **SHIPPED** | [XLA horizontal_loop_fusion.h](https://chromium.googlesource.com/external/github.com/tensorflow/tensorflow/+/285f3989d3c1912769145fde65c882cf0818c464/third_party/xla/xla/service/gpu/horizontal_loop_fusion.h) |
| Horizontal fusion of *small dots* | **SHIPPED** (XLA DotMerger) | [xla.proto](https://github.com/openxla/xla/blob/main/xla/xla.proto) |
| Grouped/persistent GEMM | **SHIPPED** | [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/v1.27.0/fe-oss-apis/gemm_fusions/grouped_gemm.html); [PyTorch blog](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel) |
| Structural split-K (2 kernels) | **SHIPPED** | [CUTLASS](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html) |
| Work-centric GEMM decomposition (Stream-K) | **RESEARCH→library** | [arXiv:2301.03598](https://arxiv.org/abs/2301.03598) |
| Joint algebraic+schedule superoptimization | **RESEARCH** | [Mirage OSDI'25](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi) |
| Post-scheduling automatic fusion | **RESEARCH** | [Hidet ASPLOS'23](https://arxiv.org/pdf/2210.09603) |
| Reduction-chain fusion with algebraic repair | **RESEARCH** | [Neptune PLDI'26](https://arxiv.org/abs/2510.08726) |
| Analytical zero-autotune GEMM parameter selection | **RESEARCH** | [tritonBLAS arXiv:2512.04226](https://arxiv.org/html/2512.04226v1) |
| Dynamic megakernels | **RESEARCH** | [Event Tensor, MLSys'26](https://mlsys.org/virtual/2026/papers.html) |
| Compiler-level horizontal *matmul* auto-fusion | **OPEN** (Inductor roadmap) | [dev-discuss](https://dev-discuss.pytorch.org/t/question-regarding-horizontal-fusion/3275) |
| Analytical shape-aware *fusion-boundary* decision | **OPEN** | none found; cf. [tritonBLAS](https://arxiv.org/html/2512.04226v1) (tiles only) |
| Split-K × epilogue placement rule | **OPEN** | tension documented in [CUTLASS](https://docs.nvidia.com/cutlass/4.5.2/media/docs/cpp/efficient_gemm.html) |
| Fusion of arbitrary matmul-following reductions in templates | **OPEN (partial)** | Inductor "grouped-reduction epilogues" just landed ([releases](https://github.com/pytorch/pytorch/releases)) |
