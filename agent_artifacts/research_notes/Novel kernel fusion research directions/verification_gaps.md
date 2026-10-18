# Verification of Specific Evidence Gaps — Novel GPU Kernel-Fusion Compiler Directions

Task: verify/refute five specific claims with primary-source evidence for a CS152 course paper on a static-shape FP32 Triton compiler (GEMM + Add/ReLU/GELU epilogue, one RTX GPU). Verification only; no scope expansion. "Could not verify" is stated explicitly rather than guessed.

Method note: ACM `dl.acm.org` returned HTTP 403 to the prior researcher; here I recovered MAGSAT metadata through DOI-indexed search results (the DOI resolver and the ACM DL listing were both indexed) rather than a direct PDF fetch. No full text of MAGSAT was obtained, so its *internal* contribution is described only at abstract level.

---

## 1. MAGSAT (ACM DOI 10.1145/3832810.3832874)

### Verified claim
The paper exists and is directly on-topic "fusion + shape". Prior note's characterization is substantially correct; only detail was missing (it was unretrievable).

### Evidence
- **Title:** "MAGSAT: Memory-Access-Guided Fusion and Shape-Adaptive Auto-Tuning for Dynamic Tensor Programs" — [DOI resolver](https://doi.org/10.1145/3832810.3832874); [ACM DL listing](https://dl.acm.org/doi/10.1145/3832810.3832874)
- **Venue:** ICPP '26 — Proceedings of the 55th International Conference on Parallel Processing. **Year:** 2026 (published 27 Sep 2026) — [ACM DL listing](https://dl.acm.org/doi/10.1145/3832810.3832874)
- **Authors:** Haodong Deng, Jianuo Sheng, Wenhao Dai (China University of Petroleum, Beijing), Fangxin Liu (Shanghai Jiao Tong University), Qingxiao Sun (Beihang University) — [DOI/Semantic Scholar-indexed listing](https://doi.org/10.1145/3832810.3832874)
- **Abstract (verbatim):** "Dynamic tensor programs are increasingly common in deep learning. Existing libraries and compilers provide or generate highly optimized kernels, but their decisions are often tied to fixed operator patterns or concrete shapes. Dynamic-shape systems reduce tuning overhead, yet they typically optimize individual operators and leave graph-level fusion opportunities underexplored. We propose MAGSAT, a unified framework that combines shape-invariant operator fusion with shape-adaptive parameter selection for dynamic workloads. MAGSAT analyzes memory-access semantics to identify fusion regions, maps them to parameterized tiled templates, and selects kernel configurations with a lightweight trait-driven analytical model. Extensive experiments demonstrate that MAGSAT achieves average speedups of 4.65× for fused operators and 2.74× for end-to-end inference over the state-of-the-art baseline." — [ACM DL listing](https://dl.acm.org/doi/10.1145/3832810.3832874)

### Actual contribution (abstract level)
Shape-invariant operator **fusion region identification guided by memory-access semantics**, mapped onto **parameterized tiled templates**, with **shape-adaptive parameter selection via a lightweight trait-driven analytical model**. Reported: 4.65× avg for fused operators, 2.74× end-to-end. It is a **dynamic-shape** framework, not a static-shape one.

### Confidence
- Existence, title, authors, venue, year, abstract: **High** (two consistent DOI-indexed primary listings).
- Detailed contribution beyond the abstract (target hardware, precision, whether FP32 GPU GEMM+epilogue specifically): **Low** — full PDF not retrieved.

### Correction to prior note
The prior note ("MAGSAT ... could not retrieve the abstract (403) ... Directly on-topic ('fusion' + 'shape')") is **not wrong but incomplete**: it is now retrievable at metadata/abstract level. Sharpening: MAGSAT's "shape" means **dynamic shapes** and its fusion is **graph-level region fusion + shape-adaptive tuning**, not static-shape FP32 GEMM+epilogue tile selection on a consumer GPU. It is adjacent prior art, not a direct hit on the project's niche. No evidence was found that MAGSAT targets FP32 GEMM epilogue register pressure on NVIDIA RTX.

---

## 2. Halide auto-scheduler — how it schedules/fuses; cost model; shape-awareness and scope

### Verified claim
The Halide auto-schedulers do **jointly search fusion and tiling** using a **hybrid learned cost model** (symbolic analysis + small neural net), for **CPU and GPU**, on **general image/vision (and some DL) pipelines** — not GEMM/epilogue-specific, and not an analytical model.

### Evidence
- **Primary source (CPU scheduler):** Adams et al., "Learning to Optimize Halide with Tree Search and Random Programs," SIGGRAPH 2019, DOI [10.1145/3306346.3322967](https://doi.org/10.1145/3306346.3322967) ([PDF](https://halide-lang.org/papers/halide_autoscheduler_2019.pdf)).
  - Enumerates schedules **backwards from outputs**; per stage it chooses (1) the **compute and storage granularity** (i.e., the fusion/inlining decision — a stage may be fused and stored at any granularity, including line-buffering) and (2) **inner and outer tilings** for parallelism/SIMD. Search = **beam search**; cost model = dot product of 27 hand-designed symbolic terms with coefficients predicted by a small NN.
- **Primary source (GPU scheduler):** Anderson et al., "Efficient Automatic Scheduling of Imaging and Vision Pipelines for the GPU," SIGGRAPH Asia 2021, DOI [10.1145/3485486](https://doi.org/10.1145/3485486) ([PDF](https://cseweb.ucsd.edu/~tzli/gpu_autoscheduler.pdf)).
  - Two-phase search ("freeze" low-cost sections), hierarchical sampling of structural schedule buckets, memoization of partial schedules. It enumerates **serial, thread, and block tile sizes** and **fusion levels** (compute_root / inline / compute-at block / compute-at thread). Cost model "combining machine learning, program analysis, and GPU architecture knowledge," building on Adams 2019. Average 1.7× faster than prior automatic solutions.
- **Search-space / cost-model parameters** confirming joint tiling+fusion: `search_space_options = "1111"` allows/disallows compute_root, inline, compute-at-block, compute-at-thread; `beam_size`, `randomize_tilings`, `shared_memory_limit_kb` — [Halide Anderson2021Params](https://halide-lang.org/docs/struct_halide_1_1_internal_1_1_autoscheduler_1_1_anderson2021_params.html).

### Shape-awareness and scope (the actual question)
- **Shape-aware?** Yes in the sense that tile sizes are chosen **per stage from that program's concrete tensor extents** at compile time (tiling candidates are generated from the declared dimension sizes, with "if the size of the iteration domain is small, the number of options is smaller"). It is **not** a shape→config analytical policy; the shapes are fixed inputs to a search.
- **Fusion?** Yes — fusion (compute/storage granularity) and tiling are searched **jointly**, not separately.
- **Scope:** **CPU and GPU**; **image/vision pipelines primarily**, with deep-learning pipelines also reported. It is **general**, not conv/GEMM-specific. No evidence found that it models **GEMM epilogue register-pressure / output-store costs** specifically.
- **Cost model:** **hybrid learned**, not purely analytical — this is the key contrast with the project's proposed analytical model.

### Confidence
**High** for mechanism and scope (primary papers + Halide source docs retrieved).

### Correction to prior note
The prior `fusion_scheduling_sota.md` noted "No primary Halide auto-scheduler source retrieved ... should be cited." That gap is now closed: Adams 2019 (CPU) and Anderson 2021 (GPU) are the primaries. No correction to the project's stance, but the prior note's implicit framing that Halide only does "aggressive early pruning" (from Ansor) understates it: Halide's search space is large and explicitly includes multi-level tiling + fusion with a learned cost model.

---

## 3. tritonBLAS (2025)

### Verified claim
Confirmed. tritonBLAS reports **94.7%** "selection efficiency" vs **exhaustive autotune** over **150,000 shapes**, using an **analytical hierarchical model**; evaluated on **AMD MI300X with FP16**. It is a **plain GEMM** selector and does **not** handle fused epilogues.

### Evidence
- **Primary source:** Swann, Osama, Guo, Nelson, Zhang, Brown, Ong, Yazdani, Siddens, Dasika, Underwood — "tritonBLAS: Triton-based Analytical Approach for GEMM Kernel Parameter Selection," arXiv:2512.04226 (3 Dec 2025) — [abstract](https://arxiv.org/abs/2512.04226), [HTML](https://arxiv.org/html/2512.04226).
- **94.7% / 150k shapes (verbatim):** "Across 150,000 GEMM shapes and real-world LLM workloads, tritonBLAS achieves 94.7% of exhaustive autotuning performance while eliminating tuning overhead." Evaluation: "150,000 random problem sizes whose dimensions are multiples of 128 less than 8193 ... tritonBLAS achieves a 94.7% selection efficiency relative to the exhaustive search." — [arXiv HTML](https://arxiv.org/html/2512.04226)
- **Hardware/precision (verbatim):** "results on an AMD Instinct™ MI300X GPU using Triton version 3.4.0 ... we choose the float16 (FP16) data type with both matrices being contiguous in K in memory." — [arXiv HTML](https://arxiv.org/html/2512.04226)
- **Hierarchical analytical model:** the model ("Origami," AMD's analytical GEMM model) decomposes the problem into instruction-, warp/register-, workgroup/shared-memory-, cache-, and global-level tiles and estimates per-iteration latency from first principles. — [arXiv HTML](https://arxiv.org/html/2512.04226); [tritonBLAS docs](https://rocm.github.io/tritonBLAS/conceptual/analytical-model.html)
- **On epilogues:** the model includes a pipeline **"epilogue" latency term**, but defined as the *store stage of the software pipeline* (writes with no compute, scaling in output tile dims `M_TM, M_TN`) — i.e., the plain GEMM output store, **not fused epilogue operations**. — [arXiv HTML, Alg. 8/9](https://arxiv.org/html/2512.04226). No mention anywhere of fusing ReLU/GELU/bias/residual epilogues; it is "a lightweight GEMM framework." — [arXiv HTML](https://arxiv.org/html/2512.04226)

### Confidence
**High** for the 94.7%/150k/MI300X/FP16 facts (verbatim primary source). **High** that fused epilogues are **not** a feature (nothing in the paper/docs describes them; it is described as a GEMM parameter selector).

### Correction to prior note
Two clarifications:
1. **"94.7%" is a selection-efficiency metric** (achieved performance ÷ best of exhaustive search), **not a speedup** and **not "of autotune" in the sense of matching an autotuner's wall performance** — it is relative to the maximum found by exhaustive search.
2. The prior note did not claim epilogue fusion; to be explicit, **tritonBLAS does NOT handle fused epilogues**. This strengthens the project's framing: the closest analytical prior art (tritonBLAS) is **tile-selection-only on plain FP16 GEMM**, on **AMD**, leaving FP32+NVIDIA+fusion untouched.

---

## 4. Critical novelty check — joint, analytical, fusion-aware tile selection incl. epilogue register-pressure/output-store costs (FP32 GEMM+epilogue, consumer NVIDIA, 2020–2026)

### Verified claim
**No published system was found that performs exactly this.** The gap appears **real but is better described as under-explored/under-documented than proven empty.** Several systems cover large parts of it, but none combines all four constraints (joint fusion+tiling ∧ analytical ∧ epilogue register-pressure/output-store cost ∧ FP32 GEMM+epilogue on consumer NVIDIA).

### Closest matches found (with scope deltas)

| System | Analytical? | Joint fusion+tile? | Epilogue register/store cost? | Target | Delta |
|---|---|---|---|---|---|
| **tritonBLAS / Origami** (2025, arXiv:2512.04226) | Yes | Tiles only | No (plain store term) | AMD MI300X, FP16 | No fusion; no NVIDIA; FP16 |
| **MAGSAT** (ICPP '26, DOI above) | Yes (trait-driven) | Fusion region + shape-adaptive params | Not stated | Dynamic shapes, graph-level | Dynamic, not static FP32/RTX; abstract-level only |
| **Halide autoschedulers** (2019/2021) | No (learned) | Yes | Not GEMM-specific | CPU+GPU, imaging/vision | Learned not analytical; not FP32 GEMM epilogue |
| **"Closed-Formula Defaults"** (2026, arXiv:2609.10937) | Yes (closed-form) | Tile derivation incl. register budget | Yes (VGPR budget; live arrays at GEMM-sync point) | **AMD CDNA**; fused **attention** | Very close, but AMD CDNA, chained-GEMM/attention (not elementwise epilogue), preprint, "code on request" |
| **"Hardware-Aware Features for CUTLASS Kernel Selection"** (2026, arXiv:2609.35587) | No (learned, GBDT/NN) | Kernel *selection*, not joint design | Evaluates "epilogue-fusion transfer" | CUTLASS GEMM (NVIDIA) | Learned selector over existing configs, not analytical joint tile design |
| **CUTLASS epilogue tile auto** (`compute_epilogue_tile_size`/`EpilogueTileAuto`) | Heuristic | Epilogue tile chosen *after* mainloop tile | SMEM/TMEM/TMA constraints (not register-pressure analytic) | NVIDIA SM90/SM100 | Not joint-analytical; relies on exhaustive autotuning |
| **TorchInductor epilogue fusion** | No (benchmark/heuristic) | No (fuses onto chosen template) | Yes, empirically (register spill / occupancy heuristics) | NVIDIA (CUDA) | Not a tile-selection model; empirical |

### Evidence for the closest matches
- Closed-Formula Defaults: derives all tile sizes analytically from a hardware descriptor; "the vector general-purpose register (VGPR) budget fixes the warp tile"; for fused attention it accounts for "all live arrays at the synchronization point between the two GEMMs, the tightest register moment in the kernel"; validated on AMD CDNA; code "available upon request." — [arXiv:2609.10937](https://arxiv.org/html/2609.10937v1). *Note: the paper states it "was developed in active collaboration with Claude (Anthropic)" — treat as an unrefereed preprint.*
- Hardware-Aware CUTLASS Selection: "explicitly representing candidate-induced hardware behavior," evaluates "epilogue-fusion transfer within CUTLASS GEMM"; **learned** (gradient-boosted/neural learning-to-rank) over 4.9M CUTLASS kernels. — [arXiv:2609.35587](https://arxiv.org/html/2609.35587v1)
- CUTLASS epilogue tile auto heuristics (SM90 builder): tile `(tile_m=64, tile_n = gcd(min(32, CTA_N), CTA_N))`; SM100 picks `(tile_m, tile_n)` to balance TMEM-datapath caps, TMA alignment, and SMEM budget ("n_perf targets the sweet spot found by benchmarking"). — [CUTLASS SM100 utils](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/cute_dsl_api/utils_sm100.html); [sm90_builder.inl](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/epilogue/collective/builders/sm90_builder.inl)
- TorchInductor decides epilogue fusion by **benchmarking** (`benchmark_epilogue_fusion`) and, more recently, by **occupancy/register heuristics** — not by an analytical joint tile model ([config.py v2.13.0](https://raw.githubusercontent.com/pytorch/pytorch/v2.13.0/torch/_inductor/config.py); [PR #175773](https://github.com/pytorch/pytorch/pull/175773)).

### Confidence
- That the exact combination was **not found**: **Moderate**. This is search-based negative evidence (~8 targeted queries, one researcher); the space (incl. theses, non-indexed blogs, and the MAGSAT/tritonBLAS PDFs not fully read) could contain a closer hit.
- Adjacent systems' scopes (listed deltas): **High** (primary sources retrieved).

### Correction / sharpening to prior note
Prior notes already asserted the open gap (novelty_gap_analysis.md Q1/Q7; fusion_scheduling_sota.md Q5 "Analytical shape-aware *fusion-boundary* decision — OPEN; none found"). This check **supports** that conclusion and adds concrete nearest neighbors that must be cited to prevent a reviewer "this is already done" objection:
- **Closed-Formula Defaults (AMD CDNA, VGPR-aware fused attention)** is the single closest "analytical tile derivation that accounts for register pressure in a fused kernel." The project's differentiators vs it must be stated: **NVIDIA consumer RTX**, **FP32 elementwise epilogue (bias/ReLU/GELU)** rather than chained-GEMM attention, and a **joint fusion-boundary + tile** decision.
- **Hardware-Aware CUTLASS Selection** is the closest work that explicitly considers **epilogue-fusion** in selection — but it is **learned**, not analytical, and selects among existing CUTLASS kernels.

### Gaps (explicit "could not verify" items)
- **Could not verify** whether MAGSAT or "Closed-Formula Defaults" include a *joint* fusion+tile analytical objective with an *epilogue output-store cost* term for FP32 on NVIDIA (MAGSAT full text not retrieved; Closed-Formula Defaults targets AMD/fused-attention).
- **No source found** that quantitatively models **epilogue register pressure + output-store cost within a tile-selection objective** for FP32 GEMM+epilogue on consumer (Ampere/Ada) NVIDIA.

---

## 5. Spot-checks

### 5a. KernelBench-Verified: speedup dropping from 1.43× to 0.88×
**Verified.**
- **Primary source:** Zhang et al., "KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?", arXiv:2607.16241 (June 2026), Meta — [abstract](https://arxiv.org/abs/2607.16241), [HTML](https://arxiv.org/html/2607.16241), [repo](https://github.com/facebookresearch/kernel_bench_verified).
- **Verbatim:** "GPT-5.5's aggregate speedup recalibrates from 1.43× under the standard protocol to 0.88×." / "the best-performing model (GPT-5.5) achieves a 0.88× geometric mean speedup, significantly lower than the 1.43× speedup observed under the standard evaluation protocol." Evaluated on **NVIDIA H200**. — [arXiv HTML](https://arxiv.org/html/2607.16241)
- **Decomposition (context):** the drop is driven primarily by enabling a **TF32 baseline** (affects 21.2% of problems) plus a **hidden four-distribution correctness suite** (11.6%); by Level 2 the TF32 swap alone moves GPT-5.5 1.67×→0.88×.
- **Confidence:** High.
- **Precision caveat:** the 1.43×→0.88× pair is specific to **GPT-5.5's aggregate geometric-mean Correct Speedup**, not a suite-wide constant; it is correct to cite it as such.

### 5b. TorchInductor PR #120275 defers epilogue fusion due to register spills
**Verified (minor wording correction).**
- **Primary source:** pytorch/pytorch PR #120275, "Defer selection of triton template," author eellison, merged ~2024-03-20 — [PR #120275](https://github.com/pytorch/pytorch/pull/120275).
- **Verbatim:** "We select a triton template, epilogue fuse, and **register spilling occurs causing it to be slower than not epilogue fusing**." Prior approach: "select from a choice from a set of triton templates and extern calls based on benchmarking inputs, then **unconditionally fuse epilogues**." New approach: "we wait to select either the Triton Template or Extern Kernel based on benchmarking results from the kernel itself and its epilogue." Reported: **4% HF training win, 10% TIMM inference win.**
- **Confidence:** High.
- **Wording correction:** the PR does not merely "defer epilogue fusion because of register spills." It **defers *template/extern selection*** and then **decides whether to fuse by benchmarking** the fused vs unfused variants; register spilling is **one** documented reason fusion can be slower, not the sole trigger. (A later PyTorch change, [PR #175773 / issue #146568 context], replaced spillage-only heuristics with occupancy/epilogue-dominance heuristics.)

---

## Summary table

| # | Claim | Verdict | Confidence |
|---|---|---|---|
| 1 | MAGSAT exists, on-topic fusion+shape (DOI 10.1145/3832810.3832874) | **Verified** (ICPP '26, 2026; dynamic-shape, graph-level fusion + trait-driven analytical model; 4.65×/2.74×) | High (metadata); Low (full contribution) |
| 2 | Halide auto-scheduler fuses+schedules jointly; hybrid learned cost model; CPU+GPU, imaging/vision | **Verified** | High |
| 3 | tritonBLAS: ~94.7% of exhaustive autotune, 150k shapes, analytical hierarchical model; MI300X/FP16; **no fused epilogues** | **Verified** (with metric caveat: it's selection efficiency, not speedup) | High |
| 4 | No system does exact joint analytical fusion-aware tile selection incl. epilogue register/store costs for FP32 GEMM+epilogue on consumer NVIDIA | **Not found / likely open** (under-documented, not proven empty) | Moderate |
| 5a | KernelBench-Verified: best speedup 1.43× → 0.88× | **Verified** (GPT-5.5 aggregate, H200) | High |
| 5b | TorchInductor PR #120275 defers epilogue fusion due to register spills | **Verified** (precisely: defers template selection; register spills one cause) | High |

## Overall caveats
- Items 1 and 4 rest partly on **unretrieved full texts** (MAGSAT PDF behind a 403; Closed-Formula Defaults is a preprint with code "on request"). Conclusions about *internal* methodology for those are abstract-level only.
- Item 4 is a **negative literature-search result**; absence of a found system is not proof of absence. A different search vocabulary (theses, NVIDIA blog posts, Chinese-language venues) could surface a closer match.
