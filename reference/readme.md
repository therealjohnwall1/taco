# about
- reference section is for external repos(not used) to be used as a study or reference for current impl

# reference executor
- `reference/executor.py` runs a Graph IR on CPU with NumPy.
- `execute(graph, inputs)` takes `{input_name: float32 ndarray}` and returns graph outputs in order.
- Covers MatMul, BiasAdd, Add, Multiply, ReLU, GELU (tanh approx), Reshape, Constant; all results are C-contiguous float32.
- Use it as the correctness baseline for lowering and future kernel work.
