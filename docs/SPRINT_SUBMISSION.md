# TPU Builder Sprint — Submission Guide & Verification Checklist

## Track Alignment
- **Project Name**: **SparseScale-TPU** — *Scalable Recommendation Model Training & Optimization on Google Cloud TPU*
- **Sprint Track**: **Open Track** — Recommendation Model (**TorchRec**), Native PyTorch on TPU (**TorchTPU**), and TPU Performance Optimization
- **Verified Cloud Environment**: Google Cloud `TPU v6e-1` (Trillium, `europe-west4-a`) + co-located regional GCS bucket (`gs://sparsescale-tpu-data-<YOUR_GCP_PROJECT_ID>`)

---

## Pre-Submission Verification Checklist

Run these checks locally before submitting your GitHub URL to the Sprint form:

- [x] **Automated Unit & Integration Tests**: `python -m pytest -v` → **7 passed, 0 warnings**
- [x] **CPU vs. TPU Numerical Parity**: Verified live on `TPU v6e-1` (`FP32 max diff = 0.000049`, `BF16 max diff = 0.000282`, both **PASS**)
- [x] **Live Google Cloud TPU `v6e-1` Benchmarks**: Recorded and archived in [reports/benchmarks/v6e1_tpu_live/benchmark_report.md](../reports/benchmarks/v6e1_tpu_live/benchmark_report.md) (**up to 136,961 samples/s**, **3.23× speedup** over debug mode, **99.0%** XLA compile cache hit rate, **0.4%** input stall)
- [x] **XProf & PyTorch Profiler Traces**: Verified TPU XPlane (`.xplane.pb`) capture + local host trace artifacts
- [x] **Multi-Chip `v6e-4` Sharding Plan**: Verified offline via `scripts/plan_sharding.py` (`Table-Row-Wise` reduces HBM imbalance from `1.341×` to `1.000×`)
- [x] **Interactive Visuals & Tutorials**:
  - [Interactive Animated Mindmap](interactive_mindmap.html)
  - [Interactive Animated Architecture Diagram](architecture_diagram.html)
  - [Step-by-Step Testing & Deployment Tutorial](TUTORIAL.md)
  - [7 Engineering Challenges Solved](CHALLENGES_SOLVED.md)
  - [Reproducible Jupyter Notebook](../notebooks/01_sparsescale_tpu_tutorial.ipynb)
- [x] **Zero Idle Cloud Spend**: All temporary TPU VMs deleted after benchmarking (`0` active nodes).
- [ ] **GitHub Repository & GitHub Pages Enabled**: Push to public GitHub repo and enable **Settings → Pages → Branch: `main`, Folder: `/docs`** so judges can open the live interactive Mindmap & Architecture Diagram directly in their browser!

---

## Copy-Paste Sprint Submission Summary

> **Title**: SparseScale-TPU: Native PyTorch Recommendation Model (DLRM / DCNv2) Optimization on Google Cloud TPU v6e
>
> **Summary**:
> SparseScale-TPU is an open-source, reproducible framework for training, optimizing, and profiling Deep Learning Recommendation Models (DLRM & DLRM-DCNv2) natively on Google Cloud TPU v6e (Trillium) using **PyTorch 2.15**, **TorchTPU 0.3.0**, **TorchRec**, **XProf**, and **Google Cloud Storage**.
>
> Rather than treating TPU training as a black box, SparseScale-TPU implements a rigorous systems-engineering workflow:
> 1. **Hardware Co-Design**: Targets TPU `v6e` (2× 3rd-gen SparseCores + 2× 256×256 BF16 MXUs, 32 GB HBM @ 1.64 TB/s) with separate dense/sparse optimizers, static-shape `KeyedJaggedTensor` batching, and threaded async prefetching (**0.4% host input stall**).
> 2. **TorchTPU Execution-Mode Ladder**: Systematically benchmarks `debug` (`DEFER_NEVER_AND_LAUNCH_BLOCKING`), `eager` (`DEFER_NEVER`), `defer_and_fuse` (`DEFER_AND_FUSE`), and `torch.compile(backend="tpu")` on live TPU `v6e-1` silicon — achieving **134.8k–136.9k samples/s** (**3.23× speedup** over debug mode, **3.1× over host CPU**, **99.0%** XLA compilation cache hit rate) while preserving strict CPU-vs-TPU numerical parity (`0.000049` FP32 / `0.000282` BF16 max logit diff).
> 3. **Real Production Challenges Solved**: Documents and resolves 7 real TPU v6e deployment issues — including `torch_tpu 0.3.0` `torch.accelerator` migration, CUDA-free `fbgemm-gpu` CPU wheels, a `tpu_gather` (`nn.Embedding` + sum) workaround for an OpenXLA `e0102` backward mismatch in `aten._embedding_bag_backward`, `libtcmalloc` preloading, zero-SSH autonomous GCS startup jobs for Spot TPUs, and `Table-Row-Wise` multi-chip sharding (`1.000×` HBM balance across `v6e-4`).

---

## 3-Minute Judge Demo Script

1. **0:00 – 0:45 (Visual Architecture & Mindmap)**: Open `docs/index.html` (GitHub Pages) → tour the **Animated Architecture Diagram** (switch live TPU `v6e-1` modes from `Debug` to `Static TPU`, toggle `Table-Wise` vs `Table-Row-Wise` sharding) and click **Guided Tour** in the **Interactive Mindmap**.
2. **0:45 – 1:45 (Local Reproduction in Terminal)**: Run `python -m pytest -v` (7/7 pass), `python scripts/verify_parity.py`, and `python scripts/plan_sharding.py --chips 4`.
3. **1:45 – 2:30 (Live TPU `v6e-1` Evidence & XProf)**: Walk through `reports/benchmarks/v6e1_tpu_live/benchmark_report.md`, `throughput_latency_comparison.png`, and explain how `defer_and_fuse` + static shaping + `libtcmalloc` cut median step latency from 85.3 ms to 27.2 ms with 99.0% compile cache hits and 0.4% input stall.
4. **2:30 – 3:00 (Challenges Solved & Next Scale)**: Highlight the 7 solved challenges (`docs/CHALLENGES_SOLVED.md`), especially the `OpenXLA e0102` `tpu_gather` fix and the autonomous zero-SSH GCS Spot TPU runner.

---

## Uploading to GitHub & Enabling GitHub Pages

```bash
# 1. Authenticate GitHub CLI (if token expired)
gh auth login -h github.com

# 2. Create public GitHub repo and push main branch
gh repo create SparseScale-TPU --public --source=. --remote=origin --push

# 3. Enable GitHub Pages from /docs on main
gh api -X POST repos/{owner}/SparseScale-TPU/pages -f source[branch]=main -f source[path]=/docs
```
Your live interactive showcase site will be published at:
`https://<your-github-username>.github.io/SparseScale-TPU/`
