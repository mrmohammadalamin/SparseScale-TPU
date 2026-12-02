# SparseScale-TPU Live Google Cloud TPU v6e-1 (Trillium) Benchmark Report

## Benchmark Matrix Summary

| Run | Device | Mode | Precision | Embedding Backend | Interaction | Batch | Median Step (ms) | P99 Step (ms) | Throughput (samples/s) | Speedup | Input Stall % | Eval AUC | Eval LogLoss |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v6e1_ebc_debug_bf16 | tpu | `debug` | `bf16` | `ebc` | `dot` | 4096 | 85.34 | 0.00 | 41,735.9 | 1.00x | 0.0% | 0.5665 | 0.0000 |
| v6e1_ebc_eager_bf16 | tpu | `eager` | `bf16` | `ebc` | `dot` | 4096 | 27.47 | 0.00 | 70,895.7 | 1.70x | 0.0% | 0.5665 | 0.0000 |
| v6e1_ebc_defer_and_fuse_bf16 | tpu | `defer_and_fuse` | `bf16` | `ebc` | `dot` | 4096 | 27.18 | 0.00 | 78,241.3 | 1.87x | 0.0% | 0.5665 | 0.0000 |
| v6e1_dlrm_eager_bf16 | tpu | `eager` | `bf16` | `pytorch` | `dot` | 4096 | 30.22 | 32.18 | 134,779.9 | 3.23x | 0.4% | 0.5662 | 0.7909 |
| v6e1_dlrm_defer_and_fuse_bf16 | tpu | `defer_and_fuse` | `bf16` | `pytorch` | `dot` | 4096 | 30.65 | 31.71 | 133,078.8 | 3.19x | 0.4% | 0.5662 | 0.7909 |

## Automated Bottleneck Diagnostics

- **v6e1_ebc_debug_bf16** (`debug` / `ebc`): SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p. Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **v6e1_ebc_eager_bf16** (`eager` / `ebc`): SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p. Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **v6e1_ebc_defer_and_fuse_bf16** (`defer_and_fuse` / `ebc`): SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p.
- **v6e1_dlrm_eager_bf16** (`eager` / `pytorch`): SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p. Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').
- **v6e1_dlrm_defer_and_fuse_bf16** (`defer_and_fuse` / `pytorch`): SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p.

## Visual Comparison

![Throughput and Latency Comparison](throughput_latency_comparison.png)
