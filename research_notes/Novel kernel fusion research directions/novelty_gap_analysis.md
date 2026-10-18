# Novelty Gap Analysis for a Shape-Aware GEMM-Epilogue Fusion Compiler (CS152, FP32, single RTX GPU)

Scope: turn a spec-only "shape-aware GEMM-fusion compiler" (Python DSL / DAG IR / static FP32 shapes / Triton codegen / BLOCK_M,N,K selection, one NVIDIA RTX GPU) into a credible workshop-or-course research contribution. Baselines assumed available: eager PyTorch, torch.compile/TorchInductor, Triton autotune, hand-written Triton.

Convention used below: **"Evidence"** = directly supported by a cited source; **"Inference"** = my reasoning from cited sources; **"Speculation"** = plausible but uncited.

---

## Q1. What is already published on shape-aware fusion, GEMM-epilogue fusion, and small DSL compilers (2020-2026)? Closest prior works, and what they leave open?

### Takeaway
GEMM-epilogue fusion and shape-aware config selection are **already implemented and autotuned in production** (TorchInductor + Triton), so they are not open as novel mechanisms. What remains genuinely open for this project is (a) FP32, static-shape behaviour on a **consumer RTX GPU** rather than datacenter A100/H100, (b) the **interaction between epilogue fusion and GEMM tiling/register pressure** (documented as a live, partly-unsolved problem even in PyTorch), and (c) **characterization/negative results** rather than a new fusion mechanism.

### Cited Findings

Closest academic prior works (the "novelty neighbourhood"):

- **Souffle** (ASPLOS 2024) is a DNN compiler that partitions the *whole* graph top-down using tensor expressions and resource constraints, beating TensorRT/XLA on A100; it targets operator-boundary fusion generally, not GEMM-epilogue specifically, and reports datacenter-GPU numbers — [Souffle, ASPLOS 2024](https://doi.org/10.1145/3617232.3624858).
- **Chimera** (HPCA 2023) targets **compute-intensive operator chains** (GEMM/conv chains), using an analytical model to choose inter-block execution order for locality, with "unified replaceable micro-kernels"; up to 2.29x over SOTA compilers on GPU. It is explicitly about *chains of compute-intensive ops*, not a single GEMM + pointwise epilogue, and its baseline is hand-tuned libraries/compilers, not a single-consumer-GPU study — [Chimera, HPCA 2023](https://doi.org/10.1109/hpca56546.2023.10071018).
- **BladeDISC** (Proc. ACM Manag. Data 2023) handles **dynamic shapes** via symbolic shape propagation and compile+runtime codegen; it beats TorchInductor *dynamic shape* by up to 7.92x. Its whole premise is *absence* of shape values — inverted from a static-shape FP32 project — [BladeDISC, PACMMOD 2023](https://doi.org/10.1145/3617327).
- **HAOTuner** (IEEE Trans. Computers 2023) is a **hardware-adaptive operator auto-tuner for dynamic shapes**, selecting micro-kernel sizes from shape *and* hardware resources; reports 26% runtime and 25% tuning-time gains. This is the closest work to "shape-aware block selection", but it targets dynamic shapes and multi-GPU-generation transfer — [HAOTuner, IEEE TC 2023](https://doi.org/10.1109/tc.2023.3288758).
- **"How Much Can We Gain From Tensor Kernel Fusion on GPUs?"** (IEEE Access 2024) is the single most relevant analytical study for a GEMM-fusion project. Key claims (evidence, from the paper): tensor-kernel fusion gives significant gains only when the fused dimensions are *small* (e.g. 64/128/256); gains **vanish as matrix width grows**; fusion is limited by **on-chip memory (shared memory + registers)**; tensor fusion requires **1D tiling** (not the usual 2D tiling) and beats 2D tiling for tall-and-narrow GEMMs; mixed-precision fusion gains exceed uniform-precision; and "parameter sweeping experiments are necessary" because gains vary by parameter/architecture — [Sun et al., IEEE Access 2024](https://doi.org/10.1109/access.2024.3411473).
- **Neptune** (2025) is the current state of the art in *advanced* fusion (attention/sequences of reductions) via dependency-breaking + algebraic repair; it beats Triton/TVM/FlexAttention and CUTLASS on 284/320 configurations. It explicitly does **not** target simple GEMM+pointwise epilogues — those are treated as already solved — [Neptune, TACO 2025 / arXiv 2510.08726](https://arxiv.org/abs/2510.08726).
- Other fusion/DSL works in the neighbourhood: **Welder** (end-to-end DL compiler for CUDA with automatic fusion/tiling and CUTLASS tensor-core templates) — [Welder GitHub](https://github.com/nox-410/Welder); **PowerFusion** (instruction-level graph IR with explicit data movement, 2023) — [PowerFusion, arXiv 2307.04995](https://arxiv.org/html/2307.04995); **KFCM** (code-motion-based kernel fusion, LCTES 2022) — [KFCM, LCTES 2022](https://doi.org/10.1145/3519941.3535078); **User-driven online SYCL fusion** (TACO 2023) — [Pérez et al., TACO 2023](https://doi.org/10.1145/3571284).
- **Operator Fusion in XLA: Analysis and Evaluation** (2023) reverse-engineers XLA's fusion *passes* and finds up to 10.56x on a specific RL workload — evidence that even 2023-era XLA fusion decisions were under-documented and empirically weak — [Snider & Liang, arXiv 2301.13062](https://arxiv.org/abs/2301.13062).

Foundational DSL/compiler references:

- **Triton** (MAPL 2019) introduced the tile/block DSL and tile-level optimization passes; the modern Triton docs confirm it auto-applies coalescing, swizzling, prefetching, vectorization, tensor-core instruction selection, shared-memory allocation, and async-copy scheduling — [Tillet et al., MAPL 2019](https://dl.acm.org/doi/10.1145/3315508.3329973); [Triton programming guide](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html).
- **PyTorch 2 / TorchInductor** (ASPLOS 2024 paper, torch.compile released March 2023) states induction's core mechanism is fusion, implemented as a **greedy, scored fusion** with `can_fuse`/`score_fusion` keyed on saved memory traffic; and that **pointwise ops fuse with matmul/conv templates** — [PyTorch 2 paper](https://docs.pytorch.org/assets/pytorch2-2.pdf); [TorchInductor dev-discuss thread](https://dev-discuss.pytorch.org/t/torchinductor-a-pytorch-native-compiler-with-define-by-run-ir-and-symbolic-shapes/747).
- **nvFuser** is a PyTorch JIT fuser for pointwise/reduction/normalization ops reporting ~1.12x (FP32 TIMM) to 1.64x geomean, with an explicit caveat that small-batch inference is CPU-overhead-limited — relevant because it shows the limits of a fuser that does *not* own GEMM — [nvFuser blog, 2022](https://pytorch.org/blog/introducing-nvfuser-a-deep-learning-compiler-for-pytorch/).
- **ML-Triton** (2025) is a multi-level Triton extension (workgroup→warp→intrinsic) reaching >95% of expert-kernel performance on Intel GPUs — evidence the "improve Triton lowering" direction is already crowded — [ML-Triton, arXiv 2503.14985](https://arxiv.org/html/2503.14985v2).

**What PyTorch/Triton already do (critical for framing "what is open"):**

- Inductor **fuses GEMM epilogues** (bias/activation/scale/residual) into the GEMM and **benchmarks a Triton GEMM template against the library call per shape** under `max-autotune` — [Inductor kernel/mm.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/kernel/mm.py); [Srikanth Malla, "Inductor: deciding what to fuse"](https://www.srikanthmalla.com/blog/ml-software/06-inductor/).
- Inductor's Triton matmul template already takes an `ACTIVATION` constexpr and applies it "while the accumulator is still in FP32" — [Triton matmul tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html).
- PyTorch already *reasons about the fusion register-pressure tradeoff*: PR #120275 (Feb 2024) changed epilogue fusion to **defer template selection until it benchmarks the epilogue**, explicitly because "we select a triton template, epilogue fuse, and **register spilling** occurs causing it to be slower than not epilogue fusing"; it reports 4% HF training / 10% TIMM inference wins — [PyTorch PR #120275](https://github.com/pytorch/pytorch/pull/120275).
- A later PyTorch change (#143408) **picks fusion when a base Triton template is slower than an external call but faster with an epilogue** — i.e. per-shape epilogue-cost-aware selection is already in the codebase — [PyTorch issue #146568](https://github.com/pytorch/pytorch/issues/146568).
- PyTorch is actively moving toward generating matmuls natively with `tl.dot` (issue #151705, Apr 2025), reporting it "matches" hand-written templates and 5–10x on gather-matmul-scatter — i.e. the "own the GEMM" direction is being pursued upstream — [PyTorch issue #151705](https://github.com/pytorch/pytorch/issues/151705).

### Inferences
- A "shape-aware GEMM-epilogue fusion compiler" as a *new mechanism* would be **re-duplicating Inductor/Triton**; reviewers will ask "how is this different from `torch.compile(mode='max-autotune')`?" — the answer must be a **measurement/characterization contribution**, not a mechanism.
- The most defensible open gap is the **epilogue-fusion × tiling interaction** (register/shared-memory pressure changing the optimal BLOCK_M/N/K), which is documented as painful in PyTorch's own tracker but never characterized systematically for **FP32 on consumer RTX GPUs**.
- The IEEE Access 2024 study's finding that fusion gains vanish as N grows strongly suggests any "we fused GEMM+ReLU and got 1.5x" claim will be shape-specific and must be reported as a **crossover curve**, not a headline speedup.

### Gaps
- No source found that directly studies **FP32 GEMM-epilogue fusion specifically on consumer RTX (Ampere/Ada) with CUDA-core FP32** (IEEE Access 2024 uses CUTLASS server + embedded GPUs and emphasizes tensor cores/mixed precision).
- No source found quantifying **autotune cost vs steady-state performance** for shape-aware GEMM config selection on static shapes for a single consumer GPU.
- No direct head-to-head benchmark found of **Triton-autotuned fused GEMM vs torch.compile max-autotune vs CUTLASS** for FP32 epilogue fusion on one RTX card — this may be simply unpublished rather than novel.

---

## Q2. Where is the "novelty bar" for a course project vs. a workshop paper? What contribution types are accepted?

### Takeaway
Workshops explicitly accept **negative results, replications+extensions, benchmarks/datasets, and methodologies** in addition to new mechanisms, and are low-barrier (often 4-page extended abstracts, no proceedings). A course project's defensible bar is a **rigorous, correct characterization** with honest baselines; a workshop bar adds **generality across a workload distribution or a reusable artifact**.

### Cited Findings
- The NeurIPS **ML for Systems workshop** CFP (NeurIPS 2026 format) solicits "novel research, systems, datasets, simulators, benchmarks, and methodologies"; it **explicitly welcomes benchmarks/datasets/methodology** and work on "compiler autotuning, adaptive runtime optimization, design-space exploration"; submissions are up to **4 pages** (excluding refs/appendices), **not required to be anonymized**, and **there are no formal proceedings** so authors may publish elsewhere — [ML for Systems CFP](http://mlforsystems.org/call_for_papers.html).
- The **RENE Workshop at ASE 2024** (Replications and Negative Results) solicited exactly two paper types: (a) replications that **extend prior work to other datasets/domains/methods**, and (b) **negative results** on reasonable-but-failed experiments **accompanied by a hypothesis** — [RENE ASE 2024 report, 2025](https://doi.org/10.1145/3743095.3743107).
- The **EMSE special issue on Replications and Negative Results** lists accepted negative-result forms including: "ablation studies... showing that [a component's] contributions are different from what was initially reported", "trivial baselines that work suspiciously well", and "experiments on (in)stability of previously published results due to hardware... including sensitivity analysis" — [EMSE RENE special issue](https://emsejournal.github.io/special_issues/2024_SI_RENE.html).
- A position paper on replication argues **a pure replication lacks novelty** and should be embedded via one of three methods: **re-evaluation, expansion, or specialization** to a domain — directly applicable to "reproduce + extend" framing — [You Can't Publish Replication Studies (and How To Anyways), 2019](https://arxiv.org/html/1908.08893).
- ACM artifact badging defines the accepted evidence tiers: **Artifacts Available** (permanently hosted, e.g. Zenodo/FigShare, DOI), **Artifacts Evaluated–Functional/Reusable**, and **Results Reproduced** — [ACM CCS 2025 artifacts CFP](https://www.sigsac.org/ccs/CCS2025/call-for-artifacts/); [RTSS 2026 AE criteria](https://2026.rtss.org/artifact/criteria/).
- AE criteria are graded on **coverage** (fraction of paper figures/tables reproducible), **instructions** (complete/comprehensive/outstanding), and **quality** (documentation + unit/system tests) — [RTSS 2026 AE criteria](https://2026.rtss.org/artifact/criteria/).
- AE norms reward **availability/reusability** over full reproduction: a HotOS XIX panel concluded availability is "paramount", that reproduction verification is often too costly for AE timeframes, and that "specialized or custom hardware solutions [may be marked] as not reproducible" — useful when framing a single-RTX artifact — [HotOS XIX panel, arXiv 2308.05762](https://doi.org/10.48550/arxiv.2308.05762).
- The NeurIPS 2019 reproducibility program introduces a **machine-learning reproducibility checklist** and reports that 36% of submissions judged error bars "not applicable" — a known weakness student papers can differentiate on by always reporting variance — [Pineau et al., JMLR 2021](https://www.jmlr.org/papers/volume22/20-303/20-303.pdf).

### Inferences
- For this project the highest-probability accepted contribution at workshop level is a **characterization + benchmark artifact** (one of: shape-sensitivity study, epilogue-fusion crossover, reproduction+extension of the IEEE-Access-style fusion analysis on RTX/FP32), not a new compiler mechanism.
- A negative result ("epilogue fusion does **not** help beyond shape X on RTX, and here is why, with roofline evidence") is explicitly in-scope for RENE-type venues and is the lowest-risk path.
- The NeurIPS-format + 4-page + non-anonymous + no-proceedings setup means the CS152 paper can be **reused nearly verbatim** as a workshop submission if the artifact is public (Zenodo DOI).

### Gaps
- No source found with explicit NeurIPS/MLSys **workshop acceptance rates** or reviewer rubrics, so the "bar" is inferred from CFP scope + artifact criteria rather than measured acceptance statistics.
- No source found describing a **course-project-specific** novelty bar.

---

## Q3. 3-5 concrete research questions/hypotheses with claim, minimal implementation, ablation, and metric

Framed to be answerable on one RTX GPU in FP32 with static shapes, using Triton + PyTorch only. Each is tagged with a likely outcome (positive or negative) — a negative outcome is still a publishable result per Q2.

### RQ1 — Epilogue fusion has a shape-dependent crossover on FP32 RTX (characterization)
- **Claim/hypothesis:** For a fixed GEMM shape, fusing a pointwise epilogue (bias, ReLU, GELU, residual) yields speedup **only below a shape-dependent (M,N,K) threshold**; above it the fused kernel is compute-bound and the epilogue is free, so speedup → 1.0 (never below 1.0 at proper configs). Corollary: the crossover AI predicted by roofline matches measurement.
- **Minimal implementation:** One Triton GEMM kernel with an `ACTIVATION: tl.constexpr` epilogue (reuse the official tutorial structure), a shape sweep, plus a roofline computation (FLOPs, DRAM bytes) for unfused two-kernel vs fused-one-kernel. Baselines: eager (two kernels) and `torch.compile`.
- **Ablation:** epilogue on/off × each activation; measure per-kernel DRAM bytes via `ncu`/Nsight to confirm the memory-traffic reduction is what causes the crossover.
- **Metric:** speedup vs unfused **as a function of shape**; achieved TFLOP/s and % of FP32 peak; DRAM bytes saved; point at which speedup falls below 1.05x within noise.
- **Expected/valuable outcome:** Positive or negative both fine; the *curve* is the contribution. Fully de-risked.

### RQ2 — Optimal tile config depends on the epilogue (the unwritten interaction)
- **Claim/hypothesis:** The best (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for a fused GEMM differs from the best config for the same GEMM without an epilogue, because epilogue register/shared-memory pressure changes occupancy, and using the *unfused-optimal* config for a fused kernel loses measurable performance.
- **Minimal implementation:** Autotune the same kernel twice (with and without epilogue) over a fixed config grid; record the argmax config per shape; then cross-apply configs (run fused kernel with the no-epilogue-best config) to measure the loss.
- **Ablation:** disable the epilogue-fusion template selection (i.e. force each config) to isolate register pressure; inspect spills/occupancy via `ncu`.
- **Metric:** % latency lost by using the wrong config; rank correlation between fused-optimal and unfused-optimal configs; spill/occupancy deltas.
- **Expected:** Likely positive; this is the most "novel-feeling" and cheapest empirical insight. Directly supported by PyTorch's own register-spill reports ([#120275](https://github.com/pytorch/pytorch/pull/120275), [#146568](https://github.com/pytorch/pytorch/issues/146568)).

### RQ3 — Is fusion's win real, or launch-overhead accounting? (deflation test)
- **Claim/hypothesis:** A significant fraction of apparent "fusion speedup" for small/medium shapes disappears once **CUDA Graph capture** removes per-kernel launch overhead; i.e. part of the win is enqueue-bound, not memory-bound.
- **Minimal implementation:** Reuse RQ1's latency harness, but add a CUDA-graph-captured variant of both fused and unfused paths; also saturate the launch queue (`torch.cuda._sleep`) as a control.
- **Ablation:** with/without CUDA graphs × shape; report both event-timed GPU time and host wall time.
- **Metric:** speedup(fused/unfused) **with and without CUDA graphs**; delta attributable to launch overhead; enqueue time vs GPU compute time.
- **Expected:** Likely a partial deflation (positive result: "X of the win was launch overhead") — valuable methodological insight, cheap to run. Evidence that CUDA graphs can dominate: TensorRT docs note CUDA graphs are **enabled by default in trtexec** and that small GEMMs/elementwise-heavy nets are enqueue-bound — [TensorRT benchmarking docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).

### RQ4 — A cheap shape→config heuristic can match exhaustive autotuning
- **Claim/hypothesis:** A small analytical/empirical cost model over (M,N,K) can pick a near-optimal tile config for fused FP32 GEMM at a fraction of Triton's exhaustive autotune time, within ~5% of the autotuned winner.
- **Minimal implementation:** Fit a simple model (e.g. roofline-based tile-size rule + lookup table) from a training shape grid; evaluate on a held-out grid. Compare to `triton.autotune` and to Inductor `max-autotune`.
- **Ablation:** model vs exhaustive-autotune vs fixed default config; vary training-grid density.
- **Metric:** steady-state speedup vs winner; **tuning time** and **compile time**; % of grid within 5%.
- **Expected:** Plausible positive but riskier: Inductor already does per-shape champion selection, so the novelty is *only* in lower tuning cost. Rank lower.

### RQ5 — Negative result: when does epilogue fusion actively hurt?
- **Claim/hypothesis:** For a specific region (large K, register-heavy epilogues like GELU+residual, or non-multiple-of-16 shapes), fusion **reduces** performance due to spills/extra register pressure/masked tail work, and the harm is predictable from occupancy metrics.
- **Minimal implementation:** Same kernel; sweep epilogue complexity × shapes including non-multiple-of-16; record when fused < unfused.
- **Ablation:** epilogue complexity ladder (identity → bias → ReLU → GELU → GELU+residual) × shape; register/spill counters.
- **Metric:** fraction of shape grid where fused is slower; regression magnitude; occupancy/spill correlation.
- **Expected:** Likely positive (a clean negative result) and explicitly in-scope for negative-results venues ([RENE](https://doi.org/10.1145/3743095.3743107), [EMSE](https://emsejournal.github.io/special_issues/2024_SI_RENE.html)).

### Gaps
- No source found pre-answering RQ2 or RQ5 for FP32 consumer GPUs, so these are the strongest genuinely-open bets; RQ4's novelty is questionable given Inductor already autotunes per shape.

---

## Q4. What baselines, workloads, and shape distributions are needed for credible claims? How should speedups be measured?

### Takeaway
Use **matched-precision** baselines (eager, `torch.compile` default, `torch.compile max-autotune`, cuBLAS, Triton-autotuned, hand-Triton/CUTLASS), a **shape ladder + skewed + non-power-of-two distribution**, and report **median + IQR/min/max with warmups, buffer rotation, fixed clocks, and CUDA-graph-disabled and -enabled variants separately**. Autotune/compile time must be reported as a separate axis from steady-state runtime.

### Cited Findings

Measurement methodology (authoritative):
- **CUTLASS GEMM Performance Measurement Methodology Guidelines** (NVIDIA): separate warmup and profiling loops; **no GPU work between profiling iterations** (no alloc/dealloc/copies); **buffer rotation** with total input footprint ≥ 2× L2 to keep caches cold; fixed-frequency vs fixed-power tests; warm up until power/clock stabilizes (GPC clocks were observed to **oscillate for ~3 seconds** before settling); large GEMMs used **10,000 warmups + 4,000 profiling iterations**; for 4096³ use **>1000 iterations** for stability; measure with `nsight-systems`/CUDA events; monitor GPC frequency with `nvidia-smi`/NVML to detect clock variability — [CUTLASS methodology guidelines](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html).
- **TensorRT benchmarking docs**: `trtexec` warms up ≥200 ms and runs ≥10 iterations or ≥3 s (whichever is longer); **CUDA graphs are enabled by default**; distinguish **Host Latency, Enqueue Time, GPU Compute Time, Total Host Walltime**; workloads with small GEMMs/elementwise ops tend to be **enqueue-bound** — [TensorRT benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).
- **NVIDIA benchmarking best practices (GTC 2019)** cover power management, NUMA, topology, and warn that event timing across streams can misattribute time — [NVIDIA GTC S9956](https://developer.nvidia.com/gtc/2019/video/s9956); [slides PDF](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9956-best-practices-when-benchmarking-cuda-applications_V2.pdf).
- **Speechmatics "How to Accurately Time CUDA Kernels in PyTorch"** (2023): CUDA events hide launch overhead *only if* preceding work keeps the queue full; for light kernels the GPU can "outrun" the CPU and the event delta wrongly includes launch overhead; fixes are to saturate the queue with `torch.cuda._sleep` or use **CUDA graphs**; always include warmup to skip JIT/codegen/cuDNN benchmarking/lazy module loading/cudaMalloc growth — [Speechmatics, 2023](https://blog.speechmatics.com/cuda-timings).
- **NVIDIA TensorRT-LLM perf skill anti-patterns**: `torch.cuda.synchronize()` inside the loop adds ~10–50 µs; `time.perf_counter()` measures host time and misses async GPU; missing warmup includes JIT/clock ramp; allocating inside the loop pollutes timing; **"reporting only mean hides variance, outliers, bimodal distributions"** — [TensorRT-LLM perf-workload-profiling SKILL.md](https://github.com/nvidia/tensorrt-llm/blob/main/.claude/skills/perf-workload-profiling/SKILL.md).
- Triton's own `do_bench` uses **quantiles (e.g. [0.5, 0.2, 0.8])**, i.e. median + inner-quantile range, and `triton.testing.perf_report` is the idiomatic harness — [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html); [GPU MODE lecture notes](https://christianjmills.com/posts/cuda-mode-notes/lecture-014/).
- Autotune **cost** is real and must be separated: for each new shape autotune compiles+benchmarks every config, "often 1–5 seconds wall clock per unique shape"; a missing `key=` silently caches one config for all shapes — [Learning Triton, Ch. 26 Autotuning](https://jangedoo.github.io/triton-book/book/07-debug-perf/26-autotuning.html).

Roofline / analysis:
- Roofline bounds attained GFLOP/s by `min(peak FLOPS, peak BW × arithmetic intensity)`; ridge point separates memory- from compute-bound; requires runtime + FLOPs + bytes (per cache level for hierarchical roofline) — [Williams et al., EECS-2008-134](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf); [NERSC roofline docs](https://docs.nersc.gov/tools/performance/roofline/); [NVIDIA GTC19 s9624](https://developer.download.nvidia.com/video/gputechconf/gtc/2019/presentation/s9624-performance-analysis-of-gpu-applications-using-the-roofline-model.pdf).
- Nsight Compute automates roofline data collection; use `--cache-control none` to avoid extra cache flushes distorting cache measurements — [NERSC](https://docs.nersc.gov/tools/performance/roofline/); [CUTLASS guidelines](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html).

Workloads/benchmark suites:
- The PyTorch 2 paper's benchmark infrastructure (**TorchBench, HuggingFace, TIMM**, 180+ models) is **open source and explicitly offered for other publications to use**; experiments repeated **100 times with 3 warmups** — [PyTorch 2 paper](https://docs.pytorch.org/assets/pytorch2-2.pdf); [benchmarks/dynamo README](https://github.com/pytorch/pytorch/blob/main/benchmarks/dynamo/README.md).
- PyTorch 2 reported torch.compile geomean speedups over eager on A100: FP32 inference 2.73x (TorchBench) / 1.47x (HF) / 2.48x (TIMM); training 1.38x / 1.24x — the number to beat and to contextualize against — [PyTorch 2 paper, Table 3](https://docs.pytorch.org/assets/pytorch2-2.pdf); [PyTorch 2.0 announcement: 43% faster training on A100, 21% FP32](
https://pytorch.org/get-started/pytorch-2.0/).

### Inference
- For a *shape-sensitivity* claim, model suites (TorchBench/HF/TIMM) are the wrong primary workload — they give few GEMM shapes. Use a **synthetic GEMM shape grid** as the primary distribution and a couple of *real models' actual per-layer GEMM shapes* (e.g. extract from a transformer MLP/attention projection) as a secondary, defensible workload.
- Because Inductor already fuses epilogues and benchmarks per shape, the fair "does fusion help" baseline is **not eager** — it is **eager, unfused Triton two-kernel** (to isolate fusion) and **torch.compile** (to show the practical gap).
- Report **median (p50) as primary**, plus p10/p90 or min/max and std; never report mean alone (evidence: Triton `do_bench` quantiles; TensorRT-LLM anti-pattern table).
- Run **two measurement modes** (CUDA graphs off = realistic per-op; on = steady-state GPU-only) and state which claim each supports.

### Required evaluation checklist (all evidence-backed)
- Warmup loop separated from timed loop; ≥3 warmups minimum, ideally until clocks settle (~3 s per CUTLASS).
- ≥1000 profiling iterations for large shapes; more for small.
- Buffer rotation ≥2× L2 to avoid cache-resident false speedups.
- Locked GPU clocks or fixed-power testing; monitor frequency via `nvidia-smi`/NVML; report if throttled.
- No allocation/copy/sync inside the timed loop; use CUDA events; one sync at end.
- Separate reporting of **steady-state runtime** vs **autotune time** vs **compile time**.
- Correctness check vs a float64 (or float32 cuBLAS) reference with max abs/rel error, on **non-multiple-of-16** shapes (Triton autotune grid bug).
- Roofline / % of peak for at least the headline kernels.

### Gaps
- No source found giving a normative **number of repetitions for a small consumer RTX GPU** specifically; CUTLASS numbers are for datacenter parts.
- No source found comparing fused-GEMM measurement practices specifically.

---

## Q5. What common mistakes make student compiler papers unconvincing?

### Takeaway
The recurring failure modes are all documented: unfair/mismatched baselines, ignoring launch overhead, cherry-picked shapes, missing correctness checks, no roofline/SOL context, single-run means with no variance, and (specific to this project) comparing to eager when the real baseline is `torch.compile` which already does epilogue fusion.

### Cited Findings
- **Reporting only mean** hides variance/outliers/bimodal distributions; **missing warmup** includes JIT/clock ramp/context init; **`perf_counter` for GPU timing** measures host time and misses async execution; **sync inside the loop** adds 10–50 µs; **allocating inside the loop** pollutes timing — [TensorRT-LLM perf skill anti-pattern table](https://github.com/nvidia/tensorrt-llm/blob/main/.claude/skills/perf-workload-profiling/SKILL.md).
- **Cache residency** produces "false performance gains" unless buffers are rotated ≥2× L2; **clock oscillation for ~3 s** means short warmups give unstable numbers — [CUTLASS methodology](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html).
- **Launch overhead**: CUDA events can wrongly include launch time when the GPU outruns the CPU on light kernels; the fix is queue saturation or CUDA graphs — otherwise fusion wins are overstated — [Speechmatics, 2023](https://blog.speechmatics.com/cuda-timings).
- **Enqueue-bound** workloads (small GEMMs, elementwise-heavy) can have throughput dominated by host overhead rather than GPU compute — so reporting "speedup" without separating host/GPU time is misleading — [TensorRT benchmarking](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html).
- **Autotune correctness trap**: a missing/wrong `key=` uses a config tuned for shape A on shape B silently; non-multiple-of-16 shapes expose grid/block mismatches — the demonstrated mitigation is testing odd shapes like 513×257 — [Learning Triton, Ch. 26](https://jangedoo.github.io/triton-book/book/07-debug-perf/26-autotuning.html).
- **Ignoring the interaction** is a mistake upstream PyTorch itself had to fix: fusing an epilogue can cause register spilling and be *slower* than not fusing, which is why template selection was deferred to benchmark the epilogue — [PyTorch PR #120275](https://github.com/pytorch/pytorch/pull/120275).
- **Unfair baseline precision**: the PyTorch 2 comparison deliberately holds the frontend constant and uses the *same precision* in eager and compiled mode; mixing FP32/TF32 or AMP invalidates speedup claims — [PyTorch 2 paper](https://docs.pytorch.org/assets/pytorch2-2.pdf).
- **Methodological errors can invalidate an otherwise well-badged paper** — a 2026 ISPA paper documented a MICRO 2024 paper (that had all three ACM badges) as having misconfigurations, statistic-interpretation errors, and an incomplete artifact, leading to incorrect key results — cautionary evidence that badges ≠ correctness — [Cleaning up the Mess, ISPASS 2026](https://doi.org/10.1109/ispass69572.2026.00029).
- **No variance reporting is endemic**: 36% of NeurIPS 2019 submissions judged error bars "not applicable" — [Pineau et al., JMLR 2021](https://www.jmlr.org/papers/volume22/20-303/20-303.pdf).

### Inferences
- The highest-leverage mistakes to explicitly pre-empt in the CS152 paper: (1) using eager as the only baseline; (2) not separating launch/autotune/compile overhead from GPU time; (3) reporting a mean over a cherry-picked shape; (4) no roofline; (5) treating x86/other-GPU results as transferable.
- Adding a **"failure analysis" / negative-result subsection** (RQ5) turns the most common reviewer objection ("fusion X doesn't help") into a contribution.

### Gaps
- No source found with a systematic survey of *student compiler-paper* errors specifically; the above is assembled from measurement-methodology and AE sources.

---

## Q6. What related-work positioning and artifact/benchmark contribution would make the project stand out?

### Takeaway
Position explicitly **against TorchInductor/Triton** ("this is what production already does; here is the residual gap on FP32 consumer hardware") and contribute either (a) a **benchmark/dataset artifact** — a shape-sensitivity corpus with measured best configs and fusion crossover — or (b) a **reproduction+extension** of the IEEE-Access tensor-fusion analysis specialized to FP32 RTX epilogue fusion, released with a DOI and unit-tested.

### Cited Findings
- Workshops explicitly list **benchmarks/datasets/simulators/methodologies** as first-class contributions and this year encourage "benchmarks, datasets, simulators, and evaluation frameworks that improve rigor, reproducibility, reliability" — [ML for Systems CFP](http://mlforsystems.org/call_for_papers.html).
- Replication+extension is a formally solicited contribution type (extend original work to other datasets/domains/methods) — [RENE ASE 2024](https://doi.org/10.1145/3743095.3743107); [EMSE RENE](https://emsejournal.github.io/special_issues/2024_SI_RENE.html).
- Artifact standouts require: permanent public hosting with DOI (Zenodo/FigShare/Dryad/Software Heritage — **GitHub alone is insufficient for the "Available" badge**), consistent/document/complete/exercisable artifacts, and independent result reproduction within tolerance — [ACM CCS 2025 artifacts](https://www.sigsac.org/ccs/CCS2025/call-for-artifacts/); [RTSS 2026 AE](https://2026.rtss.org/artifact/criteria/).
- "Reusable" artifacts need documentation sufficient for reuse in other settings + common data/code standards; "Results Reproduced" requires independent re-generation within tolerance — [RTSS 2026 AE criteria](https://2026.rtss.org/artifact/criteria/); [SPIN 2026 AE](https://spin-web.github.io/SPIN2026/artifacts).
- EuroSys 5-years-of-AE work and the HotOS panel both show **availability/reusability is valued over full reproduction** and that custom hardware can be excused — so a single-GPU artifact is acceptable if well documented — [EuroSys AE lessons, 2025](https://doi.org/10.1145/3736731.3746152); [HotOS XIX panel](https://doi.org/10.48550/arxiv.2308.05762).
- PyTorch's own benchmark infra is open and reusable, so a project can *reuse* rather than rebuild it — [benchmarks/dynamo README](https://github.com/pytorch/pytorch/blob/main/benchmarks/dynamo/README.md).

### Inferences
- Sharpen the contribution statement as: **"We do not propose a new fusion mechanism. We characterize when GEMM-epilogue fusion pays off in FP32 on a consumer RTX GPU, and we show that X% of reported gains are launch-overhead artifacts / that the fused-optimal tile config differs from the unfused-optimal by Y%."** This is defensible against "Inductor already does that."
- The standout artifact is a **shape × epilogue × {fused, unfused, torch.compile} measurement corpus** with per-shape chosen configs, timing distributions, and roofline data, released on Zenodo with a DOI, a one-command reproduction script, and unit tests (satisfying up to "Reusable"/"Results Reproduced").
- Explicitly cite and localize the IEEE Access 2024 findings ([sun2024fusion](https://doi.org/10.1109/access.2024.3411473)) — reproducing their "gains vanish as N grows" on RTX/FP32 is itself a legitimate extension.

### Gaps
- No source found for a standard public **shape-sensitivity benchmark for fused GEMM**; a gap, but also means no ready comparison corpus exists (a risk for "Results Reproduced" — own corpus must be self-consistent).

---

## Q7. Which candidate directions are likely to yield a real result within a semester? Ranked by risk/reward

Ranked best-first (reward = defensibility/publishability; risk = chance of a null/uninteresting or already-done result; "result" includes a clean negative result).

| Rank | Direction | Reward (workshop) | Risk | Why (evidence) | Minimal deliverable |
|---|---|---|---|---|---|
| 1 | **Epilogue-fusion crossover + roofline characterization in FP32 on RTX (RQ1)** | High: clean, quantitative, reusable benchmark | Low | IEEE Access 2024 shows gains vanish as N grows and depend on parameters, but for tensor/mixed-precision on server+embedded, not FP32 RTX — [source](https://doi.org/10.1109/access.2024.3411473) | Shape×activation speedup curve + roofline + DRAM-byte reduction |
| 2 | **Fused-optimal vs unfused-optimal tile config interaction (RQ2)** | High: the "unwritten" insight; directly motivated by PyTorch's own spill bugs | Low-Med | PyTorch deferred epilogue template selection because of register spilling — [PR #120275](https://github.com/pytorch/pytorch/pull/120275); XPU spill [#146568](https://github.com/pytorch/pytorch/issues/146568) | Config-argmax map fused vs unfused + cross-application loss |
| 3 | **Launch-overhead deflation via CUDA graphs (RQ3)** | Med-High: methodological contribution; few people quantify it | Low | Enqueue-bound workloads and default CUDA graphs in TensorRT — [TensorRT docs](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html); event-timing pitfalls — [Speechmatics](https://blog.speechmatics.com/cuda-timings) | Speedup with/without graphs + overhead split |
| 4 | **Negative result: fusion hurts at large K / heavy epilogues / non-multiple-of-16 (RQ5)** | Med-High: explicitly solicited by negative-result venues | Low-Med | RENE/EMSE scope — [RENE](https://doi.org/10.1145/3743095.3743107), [EMSE](https://emsejournal.github.io/special_issues/2024_SI_RENE.html); register spill evidence | Grid-fraction-where-slower + occupancy correlation |
| 5 | **Reproduction+extension of IEEE-Access tensor-fusion study on RTX/FP32 (Q6)** | Med: safe, clear scope | Low-Med (novelty must be added) | Replication needs added novelty (re-evaluate/expand/specialize) — [position paper](https://arxiv.org/html/1908.08893) | Their N-sweep reproduced + FP32/epilogue specialization |
| 6 | **Cheap shape→config heuristic vs exhaustive autotune (RQ4)** | Low-Med: Inductor already autotunes per shape | High (novelty erosion) | Inductor benchmarks templates per shape — [mm.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/kernel/mm.py); HAOTuner already does shape+hardware config — [source](https://doi.org/10.1109/tc.2023.3288758) | Model vs autotune (perf and tuning time) |
| 7 | **Build a new DSL/DAG-IR compiler mechanism (original spec's implied contribution)** | Low for workshop | Very High | Duplicates Triton/Inductor; Triton lowering actively extended (ML-Triton) — [arXiv 2503.14985](https://arxiv.org/html/2503.14985v2); native matmul work underway [#151705](https://github.com/pytorch/pytorch/issues/151705) | N/A |

### Inferences
- The spec's original emphasis (Python DSL + DAG IR + Triton codegen + block selection) is **the high-risk, low-reward path**; the same implementation effort re-framed as **measurement infrastructure** (config sweeps, harness, correctness checks, roofline) converts it into ranks 1–4.
- Recommended semester plan: build the harness once (shape sweep, both fused/unfused Triton kernels, CUDA-graph toggle, ncu byte counters, p50/p90, correctness on odd shapes) — it answers RQ1, RQ2, RQ3, and RQ5 from a **single** implementation, maximizing the chance of at least one publishable result.
- If time permits, layer RQ4 (heuristic) and Q6 (reproduction+extension) on top using the same harness; both reuse all measurements.

### Gaps
- Prioritization assumes no access to the actual RTX model, ncu license, and PyTorch/Triton versions; the FP32 tensor-core/TF32 behaviour of the specific card strongly affects RQ1/RQ2 outcomes and could not be resolved from literature.

---

## Cross-cutting caveats (speculation vs evidence)

- **Evidence**: the measurement-methodology rules, artifact criteria, workshop scopes, and the existence/behaviour of Inductor/Triton epilogue fusion are all directly sourced above.
- **Inference**: the claim that "shape-aware GEMM-epilogue fusion on FP32 consumer RTX is genuinely under-published" is inferred from the *absence* of such studies in the sources found; it is not positively proven, and a literature search with different terms (e.g. sysl, RTX-specific blog posts, theses) could reveal prior work.
- **Speculation**: predicted numerical outcomes (exact crossover shapes, exact % of launch-overhead deflation) are not supported by any source and must be measured; they are stated only as hypotheses to be tested.
