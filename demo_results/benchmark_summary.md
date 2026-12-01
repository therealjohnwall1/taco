# Benchmark summary

| workload | shape | variant | time (ms) | speedup | TFLOP/s | launches | max error |
|---|---|---:|---:|---:|---:|---:|---:|
| matmul | square_small | torch_unfused | 0.027 | 1.00x | 0.15 | 1 | 0.00e+00 |
| matmul | square_small | fused_shape_aware | 0.051 | 0.53x | 0.08 | 1 | 1.91e-05 |
| matmul | square_small | fused_fixed_tile | 0.071 | 0.39x | 0.06 | 1 | 1.91e-05 |
| matmul | square_large | torch_unfused | 2.221 | 1.00x | 0.97 | 3 | 0.00e+00 |
| matmul | square_large | fused_shape_aware | 1.031 | 2.15x | 2.08 | 1 | 0.00e+00 |
| matmul | square_large | fused_fixed_tile | 1.119 | 1.98x | 1.92 | 1 | 0.00e+00 |
| matmul | tall | torch_unfused | 0.120 | 1.00x | 1.11 | 1 | 0.00e+00 |
| matmul | tall | fused_shape_aware | 0.112 | 1.07x | 1.19 | 1 | 4.96e-05 |
| matmul | tall | fused_fixed_tile | 0.138 | 0.87x | 0.97 | 1 | 4.96e-05 |
| matmul_bias | square_small | torch_unfused | 0.044 | 1.00x | 0.10 | 2 | 0.00e+00 |
| matmul_bias | square_small | fused_shape_aware | 0.050 | 0.87x | 0.08 | 1 | 1.53e-05 |
| matmul_bias | square_small | fused_fixed_tile | 0.072 | 0.61x | 0.06 | 1 | 1.53e-05 |
| matmul_bias | square_large | torch_unfused | 2.268 | 1.00x | 0.95 | 1 | 0.00e+00 |
| matmul_bias | square_large | fused_shape_aware | 1.041 | 2.18x | 2.06 | 1 | 0.00e+00 |
| matmul_bias | square_large | fused_fixed_tile | 1.123 | 2.02x | 1.91 | 1 | 0.00e+00 |
| matmul_bias | tall | torch_unfused | 0.141 | 1.00x | 0.95 | 2 | 0.00e+00 |
| matmul_bias | tall | fused_shape_aware | 0.118 | 1.19x | 1.14 | 1 | 5.72e-05 |
| matmul_bias | tall | fused_fixed_tile | 0.140 | 1.00x | 0.96 | 1 | 5.72e-05 |
| matmul_bias_relu | square_small | torch_unfused | 0.055 | 1.00x | 0.08 | 3 | 0.00e+00 |
| matmul_bias_relu | square_small | fused_shape_aware | 0.044 | 1.26x | 0.10 | 1 | 1.53e-05 |
| matmul_bias_relu | square_small | fused_fixed_tile | 0.082 | 0.67x | 0.05 | 1 | 1.53e-05 |
| matmul_bias_relu | square_large | torch_unfused | 2.349 | 1.00x | 0.91 | 2 | 0.00e+00 |
| matmul_bias_relu | square_large | fused_shape_aware | 1.028 | 2.29x | 2.09 | 1 | 0.00e+00 |
| matmul_bias_relu | square_large | fused_fixed_tile | 1.125 | 2.09x | 1.91 | 1 | 0.00e+00 |
| matmul_bias_relu | tall | torch_unfused | 0.159 | 1.00x | 0.85 | 3 | 0.00e+00 |
| matmul_bias_relu | tall | fused_shape_aware | 0.110 | 1.45x | 1.22 | 1 | 4.20e-05 |
| matmul_bias_relu | tall | fused_fixed_tile | 0.139 | 1.14x | 0.96 | 1 | 4.20e-05 |
| matmul_bias_gelu | square_small | torch_unfused | 0.053 | 1.00x | 0.08 | 3 | 0.00e+00 |
| matmul_bias_gelu | square_small | fused_shape_aware | 0.041 | 1.30x | 0.10 | 1 | 1.91e-05 |
| matmul_bias_gelu | square_small | fused_fixed_tile | 0.078 | 0.68x | 0.05 | 1 | 1.91e-05 |
| matmul_bias_gelu | square_large | torch_unfused | 2.155 | 1.00x | 1.00 | 2 | 0.00e+00 |
| matmul_bias_gelu | square_large | fused_shape_aware | 1.097 | 1.96x | 1.96 | 1 | 4.77e-07 |
| matmul_bias_gelu | square_large | fused_fixed_tile | 1.161 | 1.86x | 1.85 | 1 | 4.77e-07 |
| matmul_bias_gelu | tall | torch_unfused | 0.158 | 1.00x | 0.85 | 3 | 0.00e+00 |
| matmul_bias_gelu | tall | fused_shape_aware | 0.118 | 1.34x | 1.14 | 1 | 4.20e-05 |
| matmul_bias_gelu | tall | fused_fixed_tile | 0.155 | 1.02x | 0.86 | 1 | 4.20e-05 |
