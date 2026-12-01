# Two-Presenter Script

**Presentation length target:** 12–14 minutes plus questions  
**Presenter split:** Sriram introduces the problem and compiler design; Andy explains evaluation, results, limitations, and conclusions. If the time limit is shorter, keep the same split and compress the marked optional sentences.

---

## Slide 1 — Title

**Speaker: Sriram — 20 seconds**

Hi everyone, we are Sriram Loganathan and Andy Van. Our project is **Optimizing Matrix Computations Through GPU Kernel Fusion**. We built a small shape-aware compiler that takes restricted Python tensor programs, analyzes and optimizes them, generates Triton GPU kernels, and evaluates whether fusion and shape-aware tiling actually improve performance.

---

## Slide 2 — Roadmap

**Speaker: Sriram — 15 seconds**

I will start with the motivation, the scope of the project, and how the compiler is designed. Andy will then explain how we evaluated it, what the benchmark results show, and what limitations and future work follow from those results.

**Transition:** The key problem starts with how frameworks execute ordinary tensor operations eagerly.

---

## Slide 3 — The problem: eager execution fragments simple layers

**Speaker: Sriram — 60 seconds**

A very common machine-learning computation is a matrix multiplication followed by a bias addition and an activation, for example \(Y = \operatorname{GELU}(AB+b)\). Conceptually that is one dense-layer operation, but an eager runtime may execute it as multiple GPU kernels: one for the matrix multiplication, one for the bias addition, and one for the activation.

That creates two kinds of overhead. First, every kernel launch has a cost, especially for small matrices. Second, and often more important, the intermediate output has to be written to global GPU memory and then read back by the next kernel. The compiler opportunity is to keep the matrix multiplication accumulator in registers, apply the bias and activation there, and write only the final output to memory.

**Transition:** We intentionally scoped the project so that we could implement this idea end-to-end rather than only discussing it abstractly.

---

## Slide 4 — Project scope

**Speaker: Sriram — 50 seconds**

The compiler supports dense, rank-two, FP32 matrices with statically known shapes. The operator set includes matrix multiplication, bias addition, elementwise addition and multiplication, ReLU, and GELU. The fused GPU backend supports one GEMM followed by a linear epilogue chain on NVIDIA hardware through Triton.

Just as importantly, the project does **not** try to be a production compiler. We do not support autodiff, sparse tensors, dynamic shapes, or arbitrary multi-GEMM graphs. That restriction let us focus on correctness, compiler structure, fusion legality, shape-aware tiling, and measurement.

**Transition:** Here is the complete pipeline that we implemented.

---

## Slide 5 — End-to-end compiler architecture

**Speaker: Sriram — 55 seconds**

The input is a small lazy Python DSL. Lowering constructs a graph IR, which is a directed acyclic graph of tensor operations with static shape, type, and device metadata. The compiler validates the graph, applies optimizer passes, and then has two interacting backend decisions: operator fusion and tile selection.

If the graph matches the supported fusion contract, the compiler generates a tiled Triton kernel and executes it on CUDA. If it does not match, compilation still produces a structured artifact explaining why, and execution can use the NumPy reference path. Compilation and execution are separate APIs, so we can inspect the generated Triton source and tile configuration without requiring a GPU.

**Transition:** The most important design principle was correctness before performance.

---

## Slide 6 — Correctness-first compiler pipeline

**Speaker: Sriram — 60 seconds**

The frontend builds lazy tensor expressions. The IR validates FP32 dtype, positive dimensions, rank-two GEMM operands, matching inner GEMM dimensions, and bias shapes. It also supports topological ordering, cycle checking, serialization, cloning, and operation-count diagnostics.

The optimizer implements algebraic simplification, common-subexpression elimination, constant folding, and dead-code elimination. The NumPy reference executor gives us a trustworthy CPU semantics for the same graph. This matters because compiler optimizations are only useful if they preserve the meaning of the program.

The alert at the bottom is a deliberate design choice: unsupported graphs are rejected or run through the reference path. The compiler does not silently generate a wrong kernel just because part of a graph looks fusable.

**Transition:** Within that correctness boundary, fusion itself is controlled by a narrow contract.

---

## Slide 7 — Fusion is a contract, not a guess

**Speaker: Sriram — 60 seconds**

The supported pattern is a single matrix multiplication followed by a linear epilogue chain. The epilogue can contain bias addition, same-shaped elementwise addition or multiplication with graph inputs, ReLU, and GELU. The output shape must remain \(M\) by \(N\) throughout the chain.

The fusion matcher rejects exactly the cases that would be easy to get wrong: residual branches, chained GEMMs, extra independent nodes, bad bias dimensions, and non-input MatMul operands. In other words, the compiler knows what it does **not** support. That makes the backend simpler and the measurements meaningful because a fused row really represents the intended pattern.

**Transition:** Once a graph is legal, the next question is how to tile it.

---

## Slide 8 — Shape-aware tiled Triton generation

**Speaker: Sriram — 70 seconds**

The tile selector uses the matrix dimensions \(M\), \(N\), and \(K\) to choose power-of-two block dimensions, the number of warps, and pipeline stages. Small or skinny matrices receive narrower tiles, while deep reductions can use wider K blocks. We also estimate the shared-memory footprint of the pipelined FP32 operand tiles and compare against a fixed \(128 \times 128 \times 32\) baseline as an ablation.

The generated kernel accumulates the GEMM in registers over a K loop. Boundary loads and stores are masked so non-divisible dimensions remain correct. The epilogue is applied to the accumulator before the final store. The runtime validates FP32 CUDA inputs, caches compiled kernels by generated-source hash, records compilation latency and launch counts, and reuses output buffers across repeated executions.

**Transition:** Before moving on, it helps to visualize what these tile parameters actually mean.

---

## Slide 9 — How matrix multiplication produces one output element

**Speaker: Sriram — 50 seconds**

Before discussing tiles, it is important to be precise about the GEMM itself. One output element \(C_{i,j}\) is the dot product of row \(i\) of \(A\) with column \(j\) of \(B\). In the example on the slide, the first row of \(A\) and the third column of \(B\) produce \(C_{0,2}\) by summing six multiply-and-add terms.

That full reduction dimension is \(K\). This matters because every output element requires reading across the same \(K\) dimension, and a tiled GPU kernel has to organize those reads so that data can be reused instead of repeatedly fetched from global memory.

**Transition:** Once we understand one output element, the next question is how thousands or millions of output elements are divided across GPU threads.

---

## Slide 10 — Divide the output into independent tiles

**Speaker: Sriram — 55 seconds**

A tiled GEMM groups output elements into blocks. In this small example, \(M=4\), \(N=8\), \(B_M=2\), and \(B_N=4\), so the output is divided into four \(2\times4\) tiles. Each tile can be computed independently in the sense that it owns a distinct rectangular region of the output, even though tiles may share input rows or columns.

The launch grid comes directly from ceiling division: \(\lceil M/B_M\rceil\) by \(\lceil N/B_N\rceil\), which is two by two here. Larger tiles mean fewer programs and more reuse per program; smaller tiles mean more parallelism but potentially less reuse. That tradeoff is why tile shape matters.

**Transition:** The remaining piece of the tiling decision is how much of the reduction dimension each iteration handles.

---

## Slide 11 — Inside one tile: process K, then fuse the epilogue

**Speaker: Sriram — 65 seconds**

Inside one output tile, the kernel iterates over \(K\) in chunks of size \(B_K\). In the example, \(K=6\) and \(B_K=2\), so there are three accumulation steps. Each step multiplies one slice of \(A\) by one slice of \(B\) and adds the partial result into the tile accumulator.

The key performance point is that this accumulator stays in registers while the kernel is running. After the K loop finishes, the fused kernel applies the bias and activation directly to that accumulator and only then writes the final output to global memory. This is the concrete mechanism behind kernel fusion: no unfused GEMM output is written just so the next kernel can read it back.

**Transition:** That completes the implementation side, so I will hand off to Andy to explain how we tested whether this design actually works and whether it is fast.

---

## Slide 12 — Evaluation setup

**Speaker: Andy — 60 seconds**

Thanks, Sriram. We benchmarked four operator chains: plain MatMul, MatMul plus bias, MatMul plus bias plus ReLU, and MatMul plus bias plus GELU. Each chain was evaluated over six shape regimes: small square, large square, tall, wide, skinny-M, and deep-K.

For every workload-shape pair, we compare PyTorch unfused eager execution, fused shape-aware Triton, and fused fixed-tile Triton. That gives 72 benchmark rows. Measurements were run on an RTX 5060 with CUDA 13.2, PyTorch 2.15, and Triton 3.9. Timing used CUDA events after warmup with 50 repetitions. The harness also records wall time, median, p95, interquartile range, throughput, memory bandwidth, kernel-launch counts, and correctness metrics.

**Transition:** Before performance, the first question is whether the compiler produces correct outputs.

---

## Slide 13 — Correctness: every benchmark row passed

**Speaker: Andy — 45 seconds**

All 72 benchmark rows completed, and all 72 correctness checks passed. Because GPU reduction order can differ from PyTorch, we use normalized L2 error rather than exact bitwise equality. The pass threshold is \(10^{-4}\), and the worst observed error was only \(1.20\times10^{-6}\), almost two orders of magnitude below the threshold.

The bars are so small because the differences are ordinary floating-point reduction-order differences, not incorrect epilogue behavior. So the fused kernels are numerically consistent with PyTorch across the full benchmark suite.

**Transition:** The next result is structural: fusion should reduce kernel launches, and it does.

---

## Slide 14 — Fusion structurally reduces kernel launches

**Speaker: Andy — 35 seconds**

Across the suite, PyTorch unfused execution averages about 2.58 CUDA kernel launches. The exact count depends on whether the workload is just a MatMul or includes bias and activation. Both fused variants launch exactly one kernel in every row.

This is independent confirmation that the fusion matcher and generated kernel are doing what the compiler claims: the complete supported chain executes as one GPU kernel.

**Transition:** Kernel count is structural, but performance is the more interesting question.

---

## Slide 15 — Speedup grows with epilogue work

**Speaker: Andy — 75 seconds**

This figure shows geometric-mean speedup over PyTorch unfused execution. The main trend is that fusion becomes more valuable as the epilogue becomes larger. Shape-aware fusion is only \(0.88\times\) for pure MatMul, because there is no epilogue to fuse and PyTorch already calls highly optimized GEMM implementations. For MatMul plus bias, shape-aware fusion reaches \(1.17\times\). For the ReLU chain it reaches \(1.53\times\), and for the GELU chain it reaches \(1.83\times\).

The fixed-tile baseline is sometimes competitive and even better for pure MatMul. That result is important because it shows shape-aware tiling is not magic. It helps in many regimes, but a single static heuristic does not dominate every shape.

**Optional sentence if time permits:** Across all workloads, the geometric means are about \(1.30\times\) for shape-aware fusion and \(1.20\times\) for fixed-tile fusion.

**Transition:** The aggregate means hide substantial shape dependence, which the heatmap shows.

---

## Slide 16 — Shape matters: speedup is workload- and shape-dependent

**Speaker: Andy — 75 seconds**

The heatmap shows speedup for each workload and matrix shape. The brightest cells are where fusion removes multiple launches and meaningful memory traffic. For example, wide MatMul plus bias plus GELU reaches \(4.95\times\), small-square MatMul plus bias plus ReLU reaches \(4.87\times\), and skinny-M MatMul plus bias plus GELU reaches \(3.89\times\).

At the same time, there are cells below \(1.0\times\). Pure MatMul on tall matrices, deep-K bias workloads, and some large square cases can be slower than PyTorch. That is not a failure of correctness; it is a performance limitation of a simple static tiling heuristic compared with highly tuned vendor implementations.

**Transition:** Let us look at the strongest case more concretely.

---

## Slide 17 — Case study: wide MatMul+Bias+GELU

**Speaker: Andy — 45 seconds**

For the wide MatMul plus bias plus GELU workload, PyTorch unfused execution takes about 0.439 milliseconds. The fused fixed-tile implementation takes about 0.124 milliseconds, and the fused shape-aware implementation takes about 0.089 milliseconds. That is approximately a \(4.95\times\) speedup for the shape-aware version.

This is the clearest demonstration of the compiler opportunity: the unfused implementation pays for multiple operations and intermediate memory traffic, while the fused implementation applies the epilogue in registers and stores only the final output.

**Transition:** The negative cases are just as important for interpreting these results honestly.

---

## Slide 18 — The negative results matter too

**Speaker: Andy — 65 seconds**

The compiler does not win everywhere. Pure MatMul is below parity in aggregate because there is no epilogue to fuse. Large square GEMMs often favor PyTorch because vendor libraries are extremely optimized for those shapes. Deep-K workloads expose that we do not implement split-K, advanced cache-aware swizzling, or autotuning.

Several matrices are also small enough that measurements are in the sub-millisecond range, so launch overhead and synchronization noise matter. The correct interpretation is not that shape-aware tiling always wins. It is that fusion helps most when there is real epilogue work whose launches and memory traffic can be eliminated.

**Transition:** That leads directly to the limitations and future work.

---

## Slide 19 — Limitations and future work

**Speaker: Andy — 55 seconds**

The current compiler supports dense FP32 rank-two tensors only, forward execution only, and a restricted single-GEMM epilogue pattern. It does not yet support residual or multi-GEMM fusion, dynamic shapes, sparse matrices, or broader operator coverage.

The natural next step is empirical autotuning: generate several legal tile configurations, measure them, and select the best per shape. After that, split-K, cache-aware swizzling, FP16 or BF16 support, broader elementwise DAG fusion, and comparisons with production compiler baselines would make the evaluation stronger.

**Transition:** Even with those limitations, the project achieved its main technical goals.

---

## Slide 20 — Conclusions

**Speaker: Andy — 55 seconds**

In conclusion, we built a complete pipeline from a Python DSL through graph IR, validation, optimization, fusion, tile selection, Triton generation, and GPU execution. All 72 verified benchmark rows passed correctness, with a worst normalized L2 error of \(1.20\times10^{-6}\). Fusion reduced every supported workload to exactly one kernel launch.

Performance was strongest where the compiler hypothesis predicted it would be: epilogue-heavy workloads. Shape-aware fusion reached a \(1.83\times\) geometric-mean speedup on MatMul plus bias plus GELU and a \(4.95\times\) best-case speedup. Just as importantly, the negative results identify exactly what the next compiler optimization should be: empirical autotuning and better GEMM scheduling.

**Transition:** We will finish by opening the floor for questions.

---

## Slide 21 — Questions?

**Speaker: Andy — 20 seconds**

Thank you for listening. The main takeaway is that fusion helps most when there is real epilogue work whose launches and memory traffic can be eliminated. We are happy to take questions.

---

## Slide 22 — References

**Speaker: neither presenter — backup slide**

Do not present this slide unless the professor asks about sources or implementation inspiration. It remains available after the Questions slide as a reference/appendix slide.

---

# Questions we should be ready to answer

- **Why normalized L2 error instead of exact equality?** FP32 reductions can execute in different orders on different GPU implementations, especially for deep-K GEMMs. Normalized L2 measures numerical consistency without requiring identical reduction order.
- **Why is shape-aware sometimes slower than fixed tiling?** The selector is a deterministic heuristic, not an autotuner. Some fixed tiles happen to have better occupancy or cache behavior for specific shapes.
- **Why compare with PyTorch eager instead of torch.compile?** PyTorch eager is the unfused baseline promised in the proposal and makes the fusion effect visible. Production compiler baselines are future work.
- **Why reject residual graphs?** The generated kernel assumes a single linear chain after one GEMM. Supporting branches would require a more general epilogue scheduler and additional correctness validation.
- **What is the strongest evidence for fusion?** Every fused benchmark row launches exactly once and passes correctness, while epilogue-heavy workloads achieve up to 4.95× speedup over PyTorch unfused execution.
