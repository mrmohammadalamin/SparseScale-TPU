# SparseScale-TPU Live Google Cloud TPU v6e-1 Benchmark Report

## Benchmark Matrix Summary

| Run | Device | Mode | Precision | Embedding Backend | Interaction | Batch | Median Step (ms) | P99 Step (ms) | Throughput (samples/s) | Speedup | Input Stall % | Eval AUC | Eval LogLoss |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bench_compile_bf16 | cpu | `compile` | `bf16` | `ebc` | `dot` | 1024 | 23.14 | 27.56 | 43,547.1 | 1.65x | 0.2% | 0.5641 | 0.7818 |
| dlrm_synth_small | cpu | `compile` | `bf16` | `ebc` | `dcnv2` | 1024 | 38.16 | 42.96 | 26,324.0 | 1.00x | 0.2% | 0.5635 | 0.7774 |
| bench_debug_bf16 | cpu | `debug` | `bf16` | `ebc` | `dot` | 1024 | 23.59 | 27.51 | 43,114.2 | 1.64x | 0.3% | 0.5641 | 0.7818 |
| bench_defer_and_fuse_bf16 | cpu | `defer_and_fuse` | `bf16` | `ebc` | `dot` | 1024 | 23.00 | 25.66 | 43,930.2 | 1.67x | 0.2% | 0.5641 | 0.7818 |
| bench_eager_bf16 | cpu | `eager` | `bf16` | `ebc` | `dot` | 1024 | 22.58 | 26.73 | 44,598.8 | 1.69x | 0.2% | 0.5641 | 0.7818 |
| dlrm_synth_small | cpu | `compile` | `bf16` | `ebc` | `dot` | 1024 | 23.77 | 29.36 | 42,161.3 | 1.60x | 0.2% | 0.5641 | 0.7818 |

## Automated Bottleneck Diagnostics

- **bench_compile_bf16** (`compile` / `ebc`): High cold-start compile latency: verify persistent XLA compile cache hits.
- **dlrm_synth_small** (`compile` / `ebc`): High cold-start compile latency: verify persistent XLA compile cache hits.
- **bench_debug_bf16** (`debug` / `ebc`): Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **bench_defer_and_fuse_bf16** (`defer_and_fuse` / `ebc`): Balanced steady-state execution.
- **bench_eager_bf16** (`eager` / `ebc`): Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **dlrm_synth_small** (`compile` / `ebc`): High cold-start compile latency: verify persistent XLA compile cache hits.

## Visual Comparison

![Throughput and Latency Comparison](throughput_latency_comparison.png)
