# Tile/Configuration Selection and Autotuning for GEMM and Fused GEMM-Epilogue Kernels

Scope: how production compilers/libraries and recent research choose GEMM tiling and launch configs, with an eye to what a **small static-shape Triton compiler for FP32 on one RTX GPU** could implement in weeks. All facts carry inline sources; inferences and gaps are separated. Dates given where known.

---

## Q1. How does Triton's autotuner work, and what are its costs and limits (search time, cold-start, per-shape caching)?

### Takeaway
Triton's `@triton.autotune` is a **user-supplied, exhaustive, benchmark-every-config-on-first-call** search cached per shape key in memory (optionally on disk). Its cost is proportional to (number of configs × M×N×K) and cold-start per new shape; it is widely avoided in production because tuning can take seconds to tens of seconds per shape and full attention tuning ran ~24 GPU-hours.

### Cited Findings
- `@triton.autotune(configs, key, ...)` evaluates all provided `triton.Config`s whenever the values of the `key` argument names change; the winner is cached. `TRITON_PRINT_AUTOTUNING=1` prints time spent autotuning and the best config. `cache_results` (default **False**) caches timings to disk. — [Triton autotune docs](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
- The autotuner "runs each config once on the actual input, times it, and remembers the winner"; the cache key is a tuple of the `key=` values; results live in `kernel.cache` and `kernel.best_config`. — [Learning Triton, Ch. 26 Autotuning](https://jangedoo.github.io/triton-book/book/07-debug-perf/26-autotuning.html)
- Benchmarking uses `do_bench(..., quantiles=(0.5, 0.2, 0.8))`; only one config (or pruned to one) skips benchmarking. — [triton/runtime/autotuner.py](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/autotuner.py)
- Omitting `key` is described as a bug: the tuner runs once on the first call, caches under an empty key, and silently reuses a config tuned for shape A on shape B. — [Learning Triton, Ch. 26](https://jangedoo.github.io/triton-book/book/07-debug-perf/26-autotuning.html)
- On ROCm the built-in autotuner "compiles and benchmarks every candidate configuration"; `TritonPersistentCacheAutotuner` (FlexGEMM) adds a benchmark-time counter and early config short-circuit. — [FlexGEMM autotuner.py](https://raw.githubusercontent.com/JeffreyXiang/FlexGEMM/6dd94a859c26ee8246888502eada3dd8ad85532e/flex_gemm/utils/autotuner.py)
- **Cold-start cost is dominated by non-kernel work.** In a Triton cost study, "the amount of overhead from sources other than compilation and kernel executions is more than half of all tuning time for most inputs"; L2 cache clearing (Triton allocates a **256 MB** buffer and clears it after each execution) alone accounted for ~21 s removed when disabled, with matmul timings essentially unchanged (91,002 ns vs 92,313 ns avg). — [Hochgraf, "Towards Cost-Efficient Autotuners … Characterizing Autotuning Costs in OpenAI's Triton" (U. Rochester CSc-290, Dec 2024)](https://www.cs.rochester.edu/u/sree/courses/csc-290-571/fall-2024/static/final-reports/ML_Sys_Project_Report_RH.pdf)
- The same study reports telemetry it added to Triton yielded **up to 2.3× faster end-to-end tuning time** and **up to 7.9× faster compilation time** via disable/reduce cache clearing, parallel compilation, and early quitting. It notes the user-set theoretical end-to-end budget was ~125 ms for its measured sizes. TritonDejavu (a fork) adds disk caching and `ConfigSpaces`. — [Hochgraf (2024)](https://www.cs.rochester.edu/u/sree/courses/csc-290-571/fall-2024/static/final-reports/ML_Sys_Project_Report_RH.pdf)
- **Hard numbers vs. analytical selection (Table II).** Triton autotune over 75 configs: 11.965 s (512³), 11.928 s (1024³), 12.303 s (2048³), 13.537 s (4096³), 48.087 s (8192³), **1383.594 s (16384³)**; an analytical selector does the same in **~50–80 µs** (5–6 orders of magnitude faster). Triton exhaustive cost is O(T·M·N·K) in problem size; grouped/batched adds a factor B. — [tritonBLAS, arXiv:2512.04226 (Dec 2025)](https://arxiv.org/html/2512.04226v1)
- Autotuning full FlashAttention v2 "took nearly 24 hours for each GPU type"; even with pre-tuned configs, looking up the config adds "around tens of microseconds to the Triton kernel launch." — [The Anatomy of a Triton Attention Kernel, arXiv:2511.11581 (Nov 2025)](https://arxiv.org/pdf/2511.11581)
- The Triton autotuner "is not being utilized in more than 90% of cases"; cross-platform differences up to nearly **20×** for complex kernels; power-of-two exploration shrinks ~790,000 possible flash-attention parameter values to ~768 per GPU type. — [GPU Performance Portability Needs Autotuning, arXiv:2505.03780](https://arxiv.org/html/2505.03780v3)
- Triton's official matmul tutorials hand-write finite config lists rather than derive them: `matmul.py` uses BM∈{64,128,256}, BN∈{32,64,128,256}, BK∈{32,64,128}, stages 2–6, warps 2–8, plus SPLIT_K∈{2,4,8,16} for IO-bound; persistent tutorial uses BM=128, BN∈{128,256}, BK∈{64,128}, stages 2–4, warps 4/8, `GROUP_SIZE_M=8`, `EPILOGUE_SUBTILE`. — [triton-lang/kernels matmul.py](https://github.com/triton-lang/kernels/blob/main/kernels/matmul.py); [tutorial 09-persistent-matmul.py](https://github.com/triton-lang/triton/blob/main/python/tutorials/09-persistent-matmul.py)
- `triton.Config` exposes exactly the knobs a static compiler would pin: kwargs (block sizes), `num_warps`, `num_stages`, `num_ctas`, **`maxnreg`** (maps to PTX `.maxnreg`), `pre_hook`, `ir_override`. — [triton.Config docs](https://triton-lang.org/main/python-api/generated/triton.Config.html)
- Triton's own config search can include an analytical pruner: `kernels/matmul.py` imports `early_config_prune` / `estimate_matmul_time` (a perf model) to prune configs before benchmarking. — [triton-lang/kernels matmul.py](https://github.com/triton-lang/kernels/blob/main/kernels/matmul.py)

### Inferences
- For a static-shape compiler, the autotuner's per-shape cold start and per-shape cache are mostly avoidable: shapes are known at compile time, so a config can be selected once at codegen and embedded, eliminating runtime lookup.
- Triton's tuner gives no cost model and no fusion awareness; it is a flat empirical search over whatever configs the author lists. Any analytical or fusion-aware selector is strictly "on top of" Triton, not replacing its search — the config list can be generated by our own heuristic and left as a single-element list (so no benchmarking runs).
- `maxnreg` being exposed is important for the epilogue-fusion angle (register pressure is a first-class, settable knob).

### Gaps
- No public, per-shape cold-start distribution for FP32 matmul on consumer RTX GPUs was found; the numbers above are FP16/BF16 on datacenter GPUs (H100, MI300X). FP32 absolute tuning times on a single RTX card are unquantified in the sources found.

---

## Q2. How do TorchInductor, CUTLASS, cuBLAS/cuBLASLt, TVM/Ansor, and Heron choose tiles?

### Takeaway
The production field splits into **empirical template search** (TorchInductor Triton path, CUTLASS profiler), **analytical ranking** to prune a template library (NVIDIA `nvMatmulHeuristics` used by CUTLASS and TorchInductor's CuteDSL backend), **vendor closed heuristics with a cache** (cuBLASLt), and **search+learned cost model** (TVM/Ansor) or **constraint-based search** (Heron). Only the newest CUTLASS/CuteDSL path uses an analytical model to *rank* before profiling; the Triton path still relies on listing candidates and benchmarking.

### Cited Findings

**TorchInductor**
- TorchInductor has GEMM autotuning backends: Triton, CUTLASS C++, cuBLAS, and (new) CuteDSL/NVGEMM. Pipeline: filter backends by shape/layout/dtype → generate candidates from each backend's template library (varying tile size, warp config) → benchmark all on target → select fastest → cache both compiled code and the selection. — [PyTorch blog: "Generating SOTA GEMMs with TorchInductor's CuteDSL backend" (Apr 2026)](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- **Epilogue fusion** is handled by a `MultiTemplate` buffer: "the top N GEMM candidates from lowering are carried forward, and possible fusions are benchmarked during scheduling"; final selection is deferred until after fusion passes. Fusion is decided **empirically**, not analytically. — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- The CuteDSL backend queries `cutlass_api` for **hundreds** of compatible tile/cluster/schedule configs, then ranks them with `nvMatmulHeuristics` (analytical model scoring estimated throughput from tile efficiency, memory bandwidth, occupancy), narrowing to **5 by default** (`nvgemm_max_profiling_configs`) before compiling+benchmarking. "Neither Triton nor CUTLASS use an analytical model in this way; they rely on benchmarking over a smaller, template-defined search space." — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- Inductor also ships **learned heuristics** ("autoheuristic") for some choices (`pad_mm`, `mixed_mm`), plus flags `max_autotune_gemm` (`TORCHINDUCTOR_MAX_AUTOTUNE_GEMM`) and `max_autotune_gemm_backends`. — [torch/_inductor/config.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)
- Reported speedups (B200, single GPU): BF16 decode shapes (M=8–64) up to **1.73×** and tall-skinny (4096,256,4096) **1.54×**; MXFP8 medium shapes up to **1.78×**; NVFP4 decoder (M≤256) up to **1.6×**. Prefill/large shapes are at parity; wide-N rectangular shapes favor ATen. End-to-end vLLM latency improved in 19/21 BF16 configs (max 6.5%). — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)

**CUTLASS**
- `DefaultGemmConfiguration` supplies default `ThreadblockShape`, `WarpShape`, `InstructionShape`, and stages per operator class + arch (e.g. Sm80). — [gemm_sparse_universal.h](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/device/gemm_sparse_universal.h)
- `cutlass_library` heuristics "reduce the search space for runtime autotuning, so that only a subset of valid kernels need to be built and profiled"; implementation uses **nvidia-matmul-heuristics**, an analytical heuristic ranking kernels by estimated performance for a problem size and hardware SKU; experimental, supports f8/f16/f32 on Hopper (sm9x) and Blackwell (sm10x). — [CUTLASS GEMM Heuristics docs](https://docs.nvidia.com/cutlass/4.6.1/media/docs/cpp/heuristics.html)
- Scheduling: persistent tile scheduler, Stream-K work decomposition for load imbalance when output tiles aren't a multiple of SMs, raster order (`heuristic`/M/N) and swizzle size for L2. — [CUTLASS Profiler docs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/profiler.html); [StreamK deepwiki](https://deepwiki.com/NVIDIA/cutlass/4.3-streamk-work-decomposition-and-scheduling)
- **Register pressure ↔ tile size ↔ epilogue coupling (key for fusion):** "The blocked structure demands a large storage allocation within the registers… The accumulator elements typically occupy at least half a thread's total register budget. Consequently, occupancy … is relatively low." Hopper warp-specialization reduces per-consumer-warp-group register pressure, "which allows larger tile sizes to be enabled"; ping-pong assigns two consumer warp groups different output tiles so one epilogue overlaps the other's math. — [CUTLASS Efficient GEMM in CUDA](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/efficient_gemm.html)
- Epilogue is a distinct phase that re-maps threads through shared memory for coalesced stores; epilogue fusions (bias, activation, quant) are expressed via the Epilogue Visitor Tree (EVT) / fusion callbacks. Compiling many fused variants with nvcc is expensive. — [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/efficient_gemm.html); [CUTLASS custom epilogue tutorial](https://docs.nvidia.com/cutlass/4.6.1/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html); [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)

**cuBLAS / cuBLASLt**
- cuBLASLt "uses heuristics to pick the most suitable matmul kernel … based on the problem sizes, GPU configuration, and other parameters," costing "tens of microseconds" of host CPU work, with an LRU-like, thread-safe **heuristics cache**; may use AVX on x86-64. — [cuBLAS 13.4 docs, Heuristics Cache](https://docs.nvidia.com/cuda/cublas/index.html)
- `cublasLtMatmulAlgoGetHeuristic` returns candidate `cublasLtMatmulHeuristicResult_t` in order of increasing estimated compute time; preferences include search mode (`CUBLASLT_SEARCH_BEST_FIT` vs `LIMITED_BY_ALGO_ID`), max workspace, math-mode mask, reduction scheme, min alignment, and **maximum wave count** (`wavesCount`). — [cuBLASLt API docs](https://github.com/ForceInjection/cuda-code-skill/blob/main/skills/cuda-knowledge/references/cublas-docs/3-using-the-cublaslt-api/3-using-the-cublaslt-api.md); [cublasLt.h (CUDA 10.2)](https://github.com/ShawnZhong/CUDA-Programming-Starter-Kit/blob/master/include/CUDA-10.2/cublasLt.h)
- `CUBLAS_GEMM_DEFAULT` = apply heuristics; explicit `CUBLAS_GEMM_ALGO0..23` have no effect on Ampere and newer. A `cublasLtMatmulTile_t` type exists (tile preference). — [cuBLAS docs](https://docs.nvidia.com/cuda/cublas/index.html)
- The `LtSgemmCustomFind` sample autotunes by querying heuristics then iterating results and timing them — i.e., vendor heuristic as a pruning front-end to empirics. — [NVIDIA CUDALibrarySamples/cuBLASLt](https://github.com/NVIDIA/CUDALibrarySamples/tree/main/cuBLASLt)

**TVM / Ansor / MetaSchedule**
- Ansor is template-free: it generates "sketches" from a few derivation rules and randomly annotates tile/parallel/unroll choices, then runs **evolutionary search guided by a learned cost model**; measured programs retrain the model. AutoTVM (before it) was template-based. — [TVM: Introducing Auto-scheduler (Ansor)](https://tvm.apache.org/2021/03/03/intro-auto-scheduler); [Ansor course slides](https://www.cl.cam.ac.uk/~ey204/teaching/ACS/R244_2025_2026/presentation/S7/ANSOR_Juntong.pdf)
- Ansor's cost model is **XGBoost regression over 164 AST-derived features**, predicting throughput; it is "orders of magnitude faster than actual measurement." — [Accelerated Auto-Tuning of GPU Kernels, ICS 2024](https://dl.acm.org/doi/fullHtml/10.1145/3650200.3656626); [TLP, arXiv:2211.03578](https://arxiv.org/html/2211.03578v2)
- Ansor vs. coordinate-descent (DPAnsor): DPAnsor is consistently faster than Ansor for budgets up to K=300 trials; at 1,000 trials Ansor becomes faster; Ansor's default budget is 10,000 trials; sampling used a budget of 300 samples/model. — [Explore as a Storm, Exploit as a Raindrop, arXiv:2406.20037](https://arxiv.org/html/2406.20037v2)
- PyTorch in compile mode "consistently outperforms Ansor" when Ansor is used *without* autotuning, but Ansor can win "in most kernels" once autotuning is enabled. — [Explore as a Storm, arXiv:2406.20037](https://arxiv.org/html/2406.20037v2)
- MetaSchedule is TVM's newer search-based auto-tuner; DLight is its rule-based GPU scheduler. — [TVM docs index](https://tvm.apache.org/docs//index.html)

**Heron**
- Heron (ASPLOS'23) frames schedule generation as a **Constraint Satisfaction Problem** over program structures; constraints (e.g., tensor-shape, memory-capacity) are enforced during exploration, pruning invalid candidates. Averages **2.71×** over four automatic-generation approaches and **2.00×** over vendor hand-tuned libraries (cuDNN/cuBLAS/PyTorch, oneDNN). Evaluated on TensorCore (T4, A100), Intel DL Boost, and TVM VTA. — [Heron, ASPLOS'23, ACM](https://dl.acm.org/doi/10.1145/3582016.3582061); [Heron PDF](https://dl.acm.org/doi/pdf/10.1145/3582016.3582061)

### Inferences
- There is a clear industry trajectory: **empirical-only (old) → analytical ranking + small empirical verification (new, CUTLASS/CuteDSL/CUTLASS heuristics)**. A tiny compiler implementing analytical selection is thus on the current industry vector, not a rehash.
- Inductor's fusion/tile coupling is *empirical* ("benchmark top-N fused variants"). An analytical, fusion-aware joint selector is not what Inductor does.
- cuBLASLt's explicit "max wave count" preference and "tile" type confirm that **wave quantization and tile shape are standard, first-class selection criteria** even in vendor code — supporting a wave-aware analytical model as mainstream-adjacent.

### Gaps
- cuBLAS/cuBLASLt's actual heuristic equations and weights are closed-source; no source found describing its internal cost function.
- No source found giving TorchInductor's exact default Triton tile list for FP32 matmul on consumer GPUs, nor its FP32-specific behavior (the blog focuses BF16/FP8/FP4).

---

## Q3. What analytical / roofline models exist for GEMM tiling and fused epilogues; how accurate, and in which shape regimes?

### Takeaway
Two 2025–2026 works are directly on point and highly accurate **for pure GEMM**: tritonBLAS (hierarchical, occupancy + cache-hit analytical model, 94.7% of exhaustive autotune) and WaveTune (wave-conditioned piecewise-bilinear latency model, near-optimal at µs overhead). Both explicitly model prologue/epilogue and wave quantization, but **neither models epilogue fusion**; classical roofline ignores wave quantization and fails (>40% error) in the small/many-wave regime.

### Cited Findings
- **Roofline** (Williams et al. 2009) and hierarchical/occupancy-augmented rooflines model throughput vs. arithmetic intensity but treat the GPU as a continuous device, obscuring wave quantization. — [WaveTune, arXiv:2604.10187](https://arxiv.org/html/2604.10187); [Hierarchical Roofline, CUG19](https://amcr.lbl.gov/wp-content/uploads/2025/11/cug19-roofline-final.pdf)
- **WaveTune (2026):** kernel latency is **wave-conditioned piecewise bilinear**: `T(G,L) ≈ αGL + βG + γL + δ`, where G = grid size (blocks) and L = K-loop iterations. Empirically: latency linear in G with R²≈0.9999 and in L with R²≈0.9988 within a fixed wave count; a **pure linear model exceeds 40% error at small wave counts but <2% at large**; a step (wave-quantization) model is the opposite. DeepGEMM exposes ~3,000 configs; joint input×config ~10¹⁵. Results: up to **1.83× kernel speedup**, **1.33× end-to-end TTFT reduction**, runtime decision overhead cut by **5 orders of magnitude** vs exhaustive search, across 3 kernels × 5 GPU archs. Uses 3 warmup + 5 measured iterations; sparse profiling parameterized by (W waves, I sub-intervals); grid sample aspect-ratio capped (ρ≤τ, e.g. τ=1.1) to avoid pathological skinny grids. — [WaveTune, arXiv:2604.10187 (Apr 2026)](https://arxiv.org/html/2604.10187)
- **tritonBLAS (2025):** a deterministic analytical model over a 5-level hierarchical tiling (instruction → register/wavefront → workgroup/shared → cache → global). Compute latency = matrix-instruction count × instruction latency (`L_MT = L_MI · N_MI`, Algorithm 3). Memory latency via a **cache-hit-rate model**: `h = 1 − U/R`, where `U = (m_t·MT + n_t·NT)·KT` (uncached reads) and `R = (m_t·n_t)(MT+NT)·KT` (total reads), then `L_mem = max(L_CU_lat, L1, L2, L_MEM)`. Occupancy/tail handled via wave count `ω = ⌈T_out/N_CU⌉` (Algorithm 4). Crucially it models **prologue and epilogue separately**: `L_epilogue = a·m_t·n_t / (H·R_mem)` — the epilogue store scales with the **output tile (MT,NT)**, not the input tile (MT,NT,KT), and occurs **once per output tile**; `L_tile = L_prologue + L_epilogue + max(L_compute,L_mem)·(⌈K/k_t⌉−1)`. — [tritonBLAS, arXiv:2512.04226 (Dec 2025)](https://arxiv.org/html/2512.04226v1)
- tritonBLAS accuracy/cost: **94.7% selection efficiency** vs exhaustive autotune over **150,000 random shapes** (dimensions multiples of 128, <8193); 50–80 µs selection; deterministic; architecture-portable via microbenchmark calibration of bandwidths/instruction latencies. Evaluated on MI300X in **FP16**; explicitly scoped out of non-GEMM (attention) and multi-GPU. It reports more variation at **low arithmetic intensity (latency-bound) problems**. — [tritonBLAS, arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
- tritonBLAS vs. Triton autotune selection time (75 configs): ~12 s at 512³ vs 70 µs; 48 s at 8192³ vs 75 µs; 1383.6 s at 16384³ vs 54 µs. — [tritonBLAS Table II, arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
- Related analytical/local modeling: DeLTA introduces a **locality-aware roofline** predicting L1/L2 traffic via cache-blocking and reuse-distance analysis; CUTLASS/cuBLAS use hand-engineered heuristics on memory traffic, register pressure, and tensor-core utilization; Ansor/AutoTVM combine analytical reuse estimates with learned correction terms. — [tritonBLAS §II-C, arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
- CUTLASS documentation gives the exact structural reason epilogue cost is tile-shaped: the epilogue re-maps accumulator fragments through shared memory and writes coalesced stencils; row-major epilogue specialization avoids a transpose for column-major output. — [CUTLASS GEMM API / Efficient Epilogue](https://docs.nvidia.com/cutlass/4.3.1/media/docs/cpp/gemm_api.html)
- nvMatmulHeuristics is an analytical model "accounting for tile efficiency, memory bandwidth, and occupancy." — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend); [CUTLASS heuristics docs](https://docs.nvidia.com/cutlass/4.6.1/media/docs/cpp/heuristics.html)

### Inferences
- A wave-aware bilinear + cache-hit-rate model is demonstrably the right *skeleton* for a small compiler's cost model; tritonBLAS-style terms are ~20 lines of Python and need only a handful of calibrated constants (SM count, SMEM/L2 bandwidth, per-SM instruction throughput, sync overhead).
- Because the tritonBLAS epilogue term already scales with the output tile, extending it to fused epilogues is the natural next step: an epilogue's extra FLOPs/loads/stores (Add/Mul/ReLU/GELU) are all output-tile-shaped, so they slot into the same `L_epilogue` term — modest additional modeling for potentially real gains.
- Both accurate models are validated mainly at **medium-to-large, high-intensity FP16/BF16** shapes; the small/irregular FP32 regime (the project's target) is exactly where sources report the most model error — a defensible research angle.

### Gaps
- No paper found that analytically models **fused GEMM-epilogue** kernel latency (register pressure, extra global load/store of the epilogue operands, activation throughput). tritonBLAS names only GEMM; DeepSeek/CUTLASS handle fusion but empirically or via EVT templates.
- No published accuracy numbers for an analytical GEMM model in **FP32 on consumer/RTX GPUs** (both tritonBLAS and nvMatmulHeuristics target datacenter parts / Hopper+).
- No source gives an analytical model for **register-spill / `maxnreg`** effects on tile feasibility; the field treats it as an empirical boundary (compile, run, observe).

---

## Q4. Recent work on learned cost models, few-shot/zero-shot autotuning, and ML-predicted configurations (2022–2026): what works, what does not, what is open?

### Takeaway
Learned models (XGBoost, GNN/Transformer, deep regressors) cut search *iterations* but add training data needs and runtime inference overhead; a 2026 result argues analytical wave models dominate them on the accuracy/generalization/overhead trilemma. "Zero-shot / one-shot" offline predictors exist but generalize poorly with no online adaptation; LLM-based kernel generation is currently weak (one-shot ≤20% baseline-matching) without heavy iteration.

### Cited Findings
- **One-Shot Tuner** (CC'22): an offline-trained Transformer predicts config performance in one shot; it "does not perform any online adaptation," unlike online approaches. — [Accelerated Auto-Tuning, ICS 2024](https://dl.acm.org/doi/fullHtml/10.1145/3650200.3656626)
- **TLP / MTL-TLP** (ASPLOS'23): a deep-learning cost model for tensor programs with a multi-task variant to share across hardware platforms; claims to "comprehensively outperform" Ansor's state-of-the-art cost model on CPU/GPU workloads. Dataset: tens of thousands of subgraphs ×6 hardware platforms, up to 4,000 programs/subgraph. — [TLP, arXiv:2211.03578](https://arxiv.org/html/2211.03578v2)
- **Accelerated Auto-Tuning** (ICS 2024): replacing Ansor's 164 features with **7 analytical features** and its GA with dynamic gradient descent achieves comparable latency in **1–2 minutes vs 10–20 minutes for 1000 trials**. — [ICS 2024](https://dl.acm.org/doi/fullHtml/10.1145/3650200.3656626)
- **WaveTune's trilemma table** classifies: offline search = high accuracy / low generalization / low runtime efficiency; expert heuristics = low accuracy / low generalization / high runtime efficiency; ML cost models = medium accuracy / medium generalization / **low runtime efficiency** (sub-ms to ms critical-path latency). WaveTune claims high/high/high. — [WaveTune, arXiv:2604.10187](https://arxiv.org/html/2604.10187)
- ML cost models' online overhead "can rival or even exceed kernel execution time" for small kernels. — [WaveTune, arXiv:2604.10187](https://arxiv.org/html/2604.10187)
- **Symbolic/dynamic-shape cost models:** DietCode (2022) and SoD² (2024) use cost models to represent shapes symbolically where full shapes are known only at runtime; Mururu et al. (2023) and Pfaffe et al. (2019) adapt tuners to non-static shapes. — [Explore as a Storm, arXiv:2406.20037](https://arxiv.org/html/2406.20037v2)
- **LLM/agent kernel generation** (counterpoint — this does *not* work zero-shot): on KernelBench (250 problems), "even the best models matched PyTorch baseline performance in fewer than 20% of cases using one-shot generation." AutoKernel runs 50–300+ iterative refinement experiments/problem instead. KernelZero co-evolves a proposer and a coder; Level 2 includes fusion patterns like MatMul+Sigmoid. — [AutoKernel, arXiv:2603.21331](https://arxiv.org/pdf/2603.21331v1); [KernelZero, arXiv:2609.33074](https://arxiv.org/pdf/2609.33074)
- Learned configs can be shipped statically: TorchInductor generates "learned heuristics to code which is shipped with the compiler" (autoheuristic for `pad_mm`, `mixed_mm`). — [torch/_inductor/config.py](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/config.py)
- Cross-platform cost of not predicting well: up to ~20× kernel-performance difference across vendors; >90% of Triton kernels are not autotuned in practice. — [GPU Performance Portability Needs Autotuning, arXiv:2505.03780](https://arxiv.org/html/2505.03780v3)
- CUDA-L2 (2025) explicitly relies on NVIDIA's `cublasLtMatmulAlgoGetHeuristic` (i.e., analytical/vendor heuristics) rather than a learned model. — [CUDA-L2, arXiv:2512.02551](https://arxiv.org/html/2512.02551v1)

### Inferences
- For a weeks-long, single-GPU, no-cluster project, a **learned cost model is a trap**: it needs training data (hundreds–thousands of measured configs) that costs GPU-hours, and it adds runtime inference overhead the project cannot amortize. Analytical selection (tritonBLAS/WaveTune style) is both cheaper to build and currently *better* than learned models on the reported trilemma.
- The most defensible "learned" contribution that fits the budget is a **tiny offline fit** of a few analytical coefficients (e.g., regress α, β, γ, δ, or cache-hit slope) from a modest measured sweep — a hybrid, not a neural cost model.
- The literature is explicit that hybrid analytical+learned (Ansor-style) is strong but data-hungry; the *open* direction is analytical models that need no training and extend to new operators/fusions.

### Gaps
- No head-to-head public benchmark of tritonBLAS/WaveTune-style analytical models vs. learned cost models on **FP32 FP32 small/irregular shapes**. Their claimed advantage is demonstrated on BF16/FP16 LLM shapes.
- No source found on **few-shot/zero-shot transfer of a tile selector across GPUs** with only microbenchmark calibration (tritonBLAS claims portability but reports only MI300X results in the text found).

---

## Q5. Is there defensible novelty for "static-shape, fusion-aware tile selection" (joint GEMM+epilogue tiles, register pressure, output stores)? What has already been done?

### Takeaway
Individual ingredients exist (analytical GEMM tiling is solved to ~95% by tritonBLAS; epilogue cost is modeled as an output-tile-shaped term; Inductor/ CUTLASS benchmark fusion empirically; register pressure is a known tile-size limiter). **No source found performs joint, analytical, fusion-aware selection of the GEMM tile and epilogue accounting for register pressure and output-store traffic** — that is the open slot. The novelty is real but must be positioned as "extend analytical tiling to fused epilogues," not "invent analytical tiling."

### Cited Findings
- **Already done (must not be claimed as new):**
  - Analytical, zero-autotune GEMM tile selection at 94.7% of exhaustive search, deterministic, µs overhead, on fixed shapes — tritonBLAS. — [arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
  - Wave-quantization-aware analytical latency model with µs selection — WaveTune. — [arXiv:2604.10187](https://arxiv.org/html/2604.10187)
  - Analytical ranking to prune GEMM template libraries (tile efficiency + bandwidth + occupancy) — nvidia-matmul-heuristics, used by CUTLASS and Inductor's CuteDSL backend. — [CUTLASS heuristics docs](https://docs.nvidia.com/cutlass/4.6.1/media/docs/cpp/heuristics.html); [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
  - Epilogue-aware cost term (epilogue store scales with output tile, once per tile) — tritonBLAS Algorithm 8. — [arXiv:2512.04226](https://arxiv.org/html/2512.04226v1)
  - Empirical fused-vs-unfused kernel selection at scheduling time (MultiTemplate, top-N candidates) — TorchInductor. — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
  - Register pressure as a tile-size constraint, and warp specialization to relieve it — CUTLASS. — [CUTLASS Efficient GEMM](https://docs.nvidia.com/cutlass/4.3.3/media/docs/cpp/efficient_gemm.html)
  - Triton exposes `maxnreg` and a "drop configs that spill" practice; spills can be ~10× slower and are caught only by benchmarking. — [triton.Config docs](https://triton-lang.org/main/python-api/generated/triton.Config.html); [Learning Triton Ch. 26](https://jangedoo.github.io/triton-book/book/07-debug-perf/26-autotuning.html)
  - CUTLASS/CuTeDSL fusion supports auxiliary loads/stores, elementwise add/mul/sub/div, and relu/sigmoid/tanh in the epilogue (EFC kernels) — the *kinds* of epilogues a plus-plus-GEMM fuser would target. — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend); [CUTLASS fused epilogue tutorial](https://docs.nvidia.com/cutlass/4.6.1/media/docs/operators/tutorials/001_gemm_with_fused_epilogue.html)
  - cuDNN ships block-scaled grouped GEMM fused with activation-backward epilogues (SwiGLU/GeGLU); Triton is described as "the easiest way to author an arbitrary fused epilogue." — [cuDNN GEMM fusions docs](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/gemm_fusions/discrete_grouped_gemm_dswiglu.html); [GEAK knowledge base](https://github.com/AMD-AGI/GEAK/blob/main/perf_knowledge/operators/gemm_epilogue_fused/backends/triton.md)
- **Explicitly out of scope in the closest prior work:** tritonBLAS's non-goals exclude non-GEMM/attention and say nothing about epilogue fusion; it is validated in FP16 and does not compute a register-pressure term. Its epilogue term assumes a plain store, not fused elementwise/activation work. — [arXiv:2512.04226 §III-A](https://arxiv.org/html/2512.04226v1)
- WaveTune models three kernels but not fusion, and is FP16/BF16. — [arXiv:2604.10187](https://arxiv.org/html/2604.10187)
- Inductor's own roadmap lists "benchmark epilogue fusion decisions" and exporting/ caching configs as **future work**, and notes "replacing cublas for an individual GEMM may not always be profitable, so epilogue fusion provides an avenue to consistently outperform cublas which can't perform any fusions." — [PyTorch CuteDSL blog](https://pytorch.org/blog/gemms-torchinductor-cutedsl-backend)
- A 2026 paper "Rewriting Transformer Blocks as GEMM-Epilogue Programs" decomposes RMSNorm into tile-local epilogue work around GEMMs — evidence the epilogue-fusion representation is an active 2026 direction. — [arXiv:2605.19269](https://arxiv.org/html/2605.19269v2)

### Inferences (the defensible novelty)
1. **Joint fusion-aware analytical model.** Extend a tritonBLAS/WaveTune-style cost model with (a) an epilogue term that adds the fused op's FLOPs and any *extra* global loads/stores (e.g., residual-add operand, bias), all output-tile-shaped, and (b) a **register-pressure feasibility constraint** linking epilogue register demand to the accumulator tile and to `maxnreg`, so the selector picks a tile that keeps the fused kernel from spilling. No source found does all three analytically.
2. **Decide fusion *and* tile jointly, analytically.** Inductor benchmarks fused vs. unfused to decide; a static compiler with known shapes could decide analytically (e.g., fuse when the epilogue's saved memory round-trip exceeds the added register/occupancy cost), then emit a single Triton config with no benchmarking.
3. **FP32 + small/irregular shapes on consumer RTX.** Both accurate analytical models target FP16/BF16 on datacenter GPUs; the low-arithmetic-intensity, small-shape regime is where they report the most error. A model tuned/validated there is a genuine, if modest, contribution.
4. Positioning: the paper's "new" claim should be **fusion-aware, static-shape, analytical tile selection with register-pressure and output-store modeling**, plus a consumer-FP32 evaluation — *not* analytical GEMM tiling per se (which tritonBLAS already does).

### Gaps
- No source found that jointly selects tiles for a GEMM and a *fused* epilogue using an analytical model; the closest are empirical (Inductor) or template-based (CUTLASS EVT).
- No analytical model of **register spills vs. tile size / epilogue complexity**; only empirical observations that spills are ~10× slower.
- No published fusion-aware roofline for FP32 small-GEMM epilogues.

---

## Q6. What is the cheapest rigorous experiment a course project can run (search-space size, #shapes, measurement noise, held-out shapes)?

### Takeaway
The established, reproducible recipe is: a **bounded tile/config grid** (dozens of configs, not thousands), a **randomized shape sweep of a few hundred–thousand shapes with a held-out split**, an **exhaustive-search oracle** on the same grid for a "selection efficiency" metric, `do_bench` with fixed warmup/reps and quantiles, and reporting **selection time vs. exhaustive time**. Codes from the prior work are explicit enough to replicate cheaply.

### Cited Findings
- **Metric to copy:** "selection efficiency" = achieved performance / max achievable in exhaustive search over the same config grid; tritonBLAS reports 94.7% over **150,000** shapes whose dimensions are multiples of 128 and <8193. — [tritonBLAS §V-A](https://arxiv.org/html/2512.04226v1)
- **Search-space / selection-time baseline:** 75 configs; Triton autotune 11.9–48 s (and 1383 s at 16384³) vs. 50–80 µs analytical. This 75-config grid is a realistic, small search space for an oracle. — [tritonBLAS Table II](https://arxiv.org/html/2512.04226v1)
- **Measurement protocol:** Phase-1 sparse structural profiling with **3 warmup + 5 measured iterations** using the PyTorch profiler; profiling budget parameterized by (W, I). — [WaveTune §IV-B/§4.2](https://arxiv.org/html/2604.10187)
- **Triton timing best practice:** use `triton.testing.do_bench(..., quantiles=(0.5,0.2,0.8))`; warm up and separate compile time from execution; for short kernels use CUDA-graph timing (`do_bench_cudagraph`); keep shapes/dtypes/cache policy/GPU conditions fixed; report cold vs warm cache explicitly; repeat before accepting a change. — [Triton tutorial 03](https://github.com/triton-lang/triton/blob/main/python/tutorials/03-matrix-multiplication.py); [Tile IR Performance Tuning Tips](https://github.com/triton-lang/Triton-to-tile-IR/blob/main/third_party/tileir/PerformanceTuningTips.md)
- **Noise sources to control:** L2 cache clearing alone caused ~21 s of overhead and, per the study, can be removed with "minimal change in min or max" matmul timings; more than half of tuning time is non-kernel overhead. — [Hochgraf (2024)](https://www.cs.rochester.edu/u/sree/courses/csc-290-571/fall-2024/static/final-reports/ML_Sys_Project_Report_RH.pdf)
- **Config-space sizing sanity:** Triton's own official matmul grid is ~20–40 configs (matmul.py lists ~17 base + IO-bound variants); persistent tutorial ~24; DeepGEMM exposes ~3,000 but a course project need not. — [triton-lang/kernels matmul.py](https://github.com/triton-lang/kernels/blob/main/kernels/matmul.py); [tutorial 09](https://github.com/triton-lang/triton/blob/main/python/tutorials/09-persistent-matmul.py); [WaveTune](https://arxiv.org/html/2604.10187)
- **Held-out methodology precedent:** learned/analytical models are trained/fit on a sampled set and evaluated on disjoint shapes; Ansor/TLP use separate data collection vs. evaluation sets; WaveTune uses sparse profiling then evaluates on unseen inputs. — [TLP, arXiv:2211.03578](https://arxiv.org/html/2211.03578v2); [WaveTune](https://arxiv.org/html/2604.10187)

### Inferences (recommended minimal protocol)
- **Grid:** ~30–75 configs = {BLOCK_M, BLOCK_N} ∈ {32,64,128,256}×{32,64,128,256} filtered by SMEM/register feasibility, BLOCK_K ∈ {16,32,64}, num_warps ∈ {2,4,8}, num_stages ∈ {2,3,4}. One RTX GPU, FP32.
- **Shapes:** ~200–500 random (M,N,K) including square, tall, wide, skinny (small M), and K-dominant; split 70/30 train/hold-out. This is two-plus orders of magnitude cheaper than tritonBLAS's 150,000 and still statistically usable for a course project.
- **Oracle:** run full exhaustive search on the same grid for a subset (say 30–50 representative shapes) to get the selection-efficiency ceiling; do not attempt it on every shape.
- **Protocol:** warmup ≥25 iters + ≥100 measured iters via `do_bench` with quantiles (0.5,0.2,0.8) or CUDA-graph timing for short kernels; fix clocks; disable Triton L2-clearing; report median and IQR; repeat the whole sweep ≥3× to characterize noise before drawing conclusions.
- **Baselines:** (a) cuBLAS/torch.matmul (FP32), (b) a fixed heuristic tile (e.g., 128×128×32), (c) TorchInductor Triton default, (d) Triton `@triton.autotune` on the same grid (as the empirical upper bound). Report selection time and kernel time separately.
- **Headline metrics:** selection efficiency vs. oracle; end-to-end kernel time vs. cuBLAS and vs. autotune; time-to-select (µs vs. seconds); accuracy of the analytical latency prediction (MAPE) on held-out shapes, reported by shape regime (especially small/low-intensity, where prior models are weakest).

### Gaps
- No source gives a statistically grounded minimum number of shapes/reps for a *course-scale* FP32 study (the cited works are datacenter-scale); the 200–500 / 3× repetition figures above are my inference, not a cited result.
- No source quantifies measurement noise (variance) for small FP32 GEMMs on consumer RTX GPUs; the project must measure its own repeatability before trusting differences.

---

## Cross-cutting notes for the report writer
- **Timeline / maturity ladder** for tile selection: AutoTVM (2018, templates) → Ansor (2020, sketches + learned cost model) → Heron (2023, CSP) → TLP/one-shot (2022–23, learned) → nvMatmulHeuristics + CuteDSL (2025–26, analytical ranking + profiling) → tritonBLAS (2025, fully analytical, 94.7%) → WaveTune (2026, wave-aware analytical). Analytical models are the current frontier, and GEMM-only.
- **The gap is fusion.** Every accurate analytical model is GEMM-only; every fusion-aware system is empirical (Inductor) or template-based (CUTLASS EVT). A static-shape compiler is uniquely positioned to make fusion+tile selection analytical because shapes are fixed. This is the paper's most defensible thesis.
- **Numbers worth quoting:** Triton autotune cost 12–48 s (to 1383 s at 16384³) vs 50–80 µs analytical; 94.7% efficiency over 150,000 shapes; up to 2.3× tuning / 7.9× compile speedup from Triton cost optimizations; >90% of Triton kernels never autotuned; ~24 GPU-hours to tune FlashAttention v2; WaveTune 1.83× kernel / 1.33× TTFT / 10⁵× lower overhead; CuteDSL NVGEMM 1.5–1.8× on decode shapes.
- **Note on dates/venues:** tritonBLAS = arXiv:2512.04226 (Dec 2025, AMD, benchmarked on MI300X); WaveTune = arXiv:2604.10187 (Apr 2026, SJTU/Alibaba); CuteDSL blog = Apr 2026; Anatomy of a Triton Attention Kernel = arXiv:2511.11581 (Nov 2025); Explore as a Storm = arXiv:2406.20037 (2024); TLP = arXiv:2211.03578 / ASPLOS'23; Heron = ASPLOS'23; Accelerated Auto-Tuning = ICS 2024. Treat the 2025–26 items as fresh preprints unless a venue is confirmed.
