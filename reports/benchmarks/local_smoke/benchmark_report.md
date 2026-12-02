# SparseScale-TPU Benchmark & Optimization Report

## Benchmark Matrix Summary

| Run | Device | Mode | Precision | Embedding Backend | Interaction | Batch | Median Step (ms) | P99 Step (ms) | Throughput (samples/s) | Speedup | Input Stall % | Eval AUC | Eval LogLoss |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bench_eager_fp32 | cpu | `eager` | `fp32` | `pytorch` | `dot` | 128 | 20.32 | 22.08 | 6,395.6 | 1.17x | 0.7% | 0.5278 | 0.7325 |
| bench_defer_and_fuse_fp32 | cpu | `defer_and_fuse` | `fp32` | `pytorch` | `dot` | 128 | 18.35 | 27.39 | 6,854.9 | 1.25x | 0.7% | 0.5278 | 0.7325 |
| bench_compile_fp32 | cpu | `compile` | `fp32` | `pytorch` | `dot` | 128 | 21.40 | 30.88 | 5,481.9 | 1.00x | 0.6% | 0.5278 | 0.7325 |

## Automated Bottleneck Diagnostics

- **bench_eager_fp32** (`eager` / `pytorch`): Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **bench_defer_and_fuse_fp32** (`defer_and_fuse` / `pytorch`): Balanced steady-state execution.
- **bench_compile_fp32** (`compile` / `pytorch`): High cold-start compile latency: verify persistent XLA compile cache hits.

## Visual Comparison

![Throughput and Latency Comparison](throughput_latency_comparison.png)
