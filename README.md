# SparseScale-TPU

**Scalable Deep Learning Recommendation Model (DLRM & DLRM-DCNv2) Training, Native TorchTPU Optimization, and XProf Profiling on Google Cloud TPU v6e (Trillium)**

[![Track](https://img.shields.io/badge/TPU%20Builder%20Sprint-Open%20Track-4285F4?logo=googlecloud)](docs/SPRINT_SUBMISSION.md)
[![Framework](https://img.shields.io/badge/PyTorch%202.15-TorchTPU%200.3.0%20%2B%20TorchRec-EE4C2C?logo=pytorch)](docs/TUTORIAL.md)
[![Verified](https://img.shields.io/badge/Verified%20Live-Google%20Cloud%20TPU%20v6e--1-34A853)](reports/benchmarks/v6e1_tpu_live/benchmark_report.md)
[![Tests](https://img.shields.io/badge/pytest-7%2F7%20passing-brightgreen)](tests/)

---

## What This Project Does (Executive Overview)

Modern recommendation and ads-ranking engines (like Meta's **DLRM** and Google's **DCNv2**) are uniquely hard to scale because every training step combines two opposing hardware workloads:

1. **Memory-Bandwidth-Bound Sparse Lookups**: Dozens of massive, Zipfian power-law categorical embedding tables (millions to hundreds of millions of rows) with irregular memory access patterns.
2. **Compute-Bound Dense Neural Networks**: Bottom MLP, feature interactions (Pairwise Dot-Product or Low-Rank Cross Network v2), and Top MLP performing heavy matrix multiplications.

**SparseScale-TPU** solves this end-to-end natively in PyTorch on **Google Cloud TPU v6e (Trillium)** using **TorchTPU 0.3.0** (`torch.device("tpu")`), **TorchRec**, **TPU SparseCore & TensorCore co-design**, **Google Cloud Storage**, and **XProf**. Instead of a toy script, it delivers a complete, reproducible systems-benchmarking codebase with live TPU `v6e-1` silicon telemetry, automated parity gates, multi-chip `v6e-4` sharding analysis, and full postmortems of 7 real production TPU issues we diagnosed and fixed.

---

## Interactive Visual Showcase & Deep-Dive Docs

> Enable **GitHub Pages** (`Settings → Pages → Branch: main → Folder: /docs`) to browse the interactive HTML visualizers directly in your browser.

| Resource | What You'll Explore |
| :--- | :--- |
| **[Interactive Docs Portal](docs/index.html)** | Unified showcase landing page with KPI cards, live TPU chart, and quick launchers |
| **[Interactive Animated Mindmap](docs/interactive_mindmap.html)** | Zoomable, searchable, animated SVG mindmap with **Guided Tour Mode** & node detail inspector |
| **[Interactive Animated Architecture Diagram](docs/architecture_diagram.html)** | Animated GCS → Host → TPU v6e (SparseCore + TensorCore) diagram with **Live Mode Replay** & interactive 4-chip `v6e-4` HBM sharding simulator |
| **[Full Step-by-Step Tutorial](docs/TUTORIAL.md)** | Extended developer guide covering local tests, GCP provisioning, XProf, and Criteo Parquet |
| **[7 Real Challenges Solved](docs/CHALLENGES_SOLVED.md)** | Full tracebacks, root-cause analysis, and code fixes from live TPU `v6e-1` runs |
| **[Sprint Submission Guide](docs/SPRINT_SUBMISSION.md)** | Open Track checklist, submission abstract, and 3-minute demo script |
| **[Jupyter Tutorial Notebook](notebooks/01_sparsescale_tpu_tutorial.ipynb)** | Interactive walkthrough notebook |

---

## System Architecture on Google Cloud TPU v6e

```mermaid
flowchart LR
    GCS["Regional GCS Bucket<br/>(Criteo Parquet + Code + Traces)"] -->|"Co-located Backbone"| PRE["Host CPU (libtcmalloc)<br/>Async Prefetch + Static KJT<br/>(0.4% Input Stall)"]
    PRE -->|"Sparse IDs"| SC["TPU v6e SparseCores (2x)<br/>26 Embedding Tables<br/>TorchRec EBC / tpu_gather"]
    PRE -->|"13 Dense Features"| TC["TPU v6e TensorCores (2x 256x256 MXU)<br/>Bottom MLP -> Dot / DCNv2 -> Top MLP<br/>(BF16 Compute, FP32 Loss)"]
    SC <-->|"Irregular Gather/Scatter"| HBM["32 GB HBM @ 1.64 TB/s"]
    TC <-->|"Contiguous Tensors"| HBM
    SC -->|"Pooled Embeddings"| TC
    TC -->|"99.0% XLA Cache Hit"| XPROF["XProf (.xplane.pb) &<br/>PyTorch Profiler"]
    TC -->|"Multi-Chip v6e-4/8"| ICI["800 GB/s 2D Torus ICI<br/>Table-Row-Wise Sharding (1.000x Balance)"]
```

### Why Google Cloud TPU `v6e` (Trillium)?

| TPU Generation | Hardware SparseCores | HBM / Chip | HBM Bandwidth | Peak BF16 | Role in SparseScale-TPU |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **TPU v5e** | **None** | 16 GiB | 819 GB/s | 197 TFLOPs | SparseCore-off ablation baseline only |
| **TPU v6e (Trillium)** | **2× 3rd-gen SparseCores** (16 tiles each) | **32 GB** (31.25 GiB usable) | **1,638 GB/s** | **918 TFLOPs** (2× `256×256` MXU) | **Primary Target (Verified Live)** — optimal price/perf with SparseCore |
| **TPU v5p** | **4× SparseCores** | 95 GiB | 2,765 GB/s | 459 TFLOPs | Large-table stretch (>100 GB embeddings) |

---

## Live Verified Google Cloud TPU `v6e-1` Benchmark Results

Every metric below was measured **live on Google Cloud TPU `v6e-1` (`europe-west4-a`)** running `PyTorch 2.15.0+cpu`, `torch_tpu 0.3.0`, `libtpu 0.0.54`, `torchrec`, `fbgemm-gpu 1.10.0+cpu`, `xprof 2.24.2`, and `libtcmalloc` (`batch_size=4096`, `BF16` mixed precision):

### 1. Numerical Parity Gate (`scripts/verify_parity.py`, CPU FP32 vs. TPU `v6e-1`)
Before measuring speedups, we verify exact forward logit, BCE loss, and Bottom MLP gradient parity on real TPU hardware:
- **TPU `v6e-1` FP32 (`debug`)**: Max Logit Diff = **`0.000049`**, Loss Diff = **`0.000001`**, Max Grad Diff = **`0.000015`** → **PASS**
- **TPU `v6e-1` BF16 (`debug`)**: Max Logit Diff = **`0.000282`**, Loss Diff = **`0.000005`**, Max Grad Diff = **`0.000015`** → **PASS**

### 2. TorchTPU Execution-Mode & Embedding Backend Ladder (`batch_size=4096`, `BF16`)

| Run | TorchTPU Mode (`torch.tpu.EagerMode`) | Embedding Backend | Median Step (ms) | Throughput (samples/s) | Speedup vs. Debug | Input Stall % | Eval AUC |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v6e1_ebc_debug_bf16` | `debug` (`DEFER_NEVER_AND_LAUNCH_BLOCKING`) | TorchRec `ebc` | 85.34 | 41,735.9 | 1.00× | — | 0.5665 |
| `v6e1_ebc_eager_bf16` | `eager` (`DEFER_NEVER`) | TorchRec `ebc` | 27.47 | 70,895.7 | 1.70× | — | 0.5665 |
| `v6e1_ebc_defer_and_fuse_bf16` | `defer_and_fuse` (`DEFER_AND_FUSE`) | TorchRec `ebc` | **27.18** | 78,241.3 | 1.87× | — | 0.5665 |
| `v6e1_dlrm_eager_bf16` | `eager` (`DEFER_NEVER`) | Static `pytorch` | 30.22 | **134,779.9** | **3.23×** | **0.4%** | 0.5662 |
| `v6e1_dlrm_defer_and_fuse_bf16` | `defer_and_fuse` (`DEFER_AND_FUSE`) | Static `pytorch` | 30.65 | **133,078.8** | **3.19×** | **0.4%** | 0.5662 |

- **Peak Steady-State Throughput Observed**: Up to **136,961 samples/s** (**3.1× faster than the TPU VM host CPU** at ~43.5k samples/s).
- **OpenXLA Compilation Cache**: **98.7%–99.0% hit rate** (`33,352 / 33,668` requests cached).
- **XProf Hardware Capture**: Wrote real TPU XPlane traces (`.xplane.pb`, 3–4 XSpace planes) via `ProfilerActivity.PrivateUse1`.

![Live TPU v6e-1 Throughput and Latency Comparison](reports/benchmarks/v6e1_tpu_live/throughput_latency_comparison.png)

### 3. Multi-Chip TPU `v6e-4` Embedding Sharding Analysis (`28.45 GB` across 4× 31.25 GiB HBM)

| Sharding Strategy | Total HBM | Max Chip HBM | Load Imbalance | Fits 75% HBM Ceiling | Per-Chip Memory (GB) |
| :--- | ---: | ---: | ---: | :---: | :--- |
| `table_wise` | 28.45 GB | 9.54 GB | **1.341×** | YES | `[9.54, 6.68, 6.12, 6.12]` |
| `row_wise` | 28.45 GB | 7.11 GB | **1.000×** | YES | `[7.11, 7.11, 7.11, 7.11]` |
| `table_row_wise` *(Recommended)* | 28.45 GB | **7.11 GB** | **1.000×** | YES | `[7.11, 7.11, 7.11, 7.11]` |

---

## What Challenges We Hit & Solved on Real TPU Hardware

Deploying native PyTorch + TorchTPU `0.3.0` + TorchRec on live Google Cloud TPU `v6e-1` uncovered **7 real engineering challenges**. Every fix is built directly into this repository (see full tracebacks in [docs/CHALLENGES_SOLVED.md](docs/CHALLENGES_SOLVED.md)):

| # | Real Problem Encountered on TPU `v6e-1` | Root Cause | Concrete Solution Built | Measured Result |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `RuntimeError: is_available is internal to TorchTPU` caused silent CPU fallback | `torch_tpu 0.3.0` restricts internal `torch.tpu.*` checks and mandates PyTorch 2.15's `torch.accelerator` API | Migrated [runtime.py](src/sparsescale/engine/runtime.py) to `torch.accelerator.*`, `torch.tpu.set_eager_mode(...)`, and `torch.tpu.get_device_properties()` | Unlocked live `tpu:0` execution (**3.1×** faster than host CPU) |
| **2** | `OSError: libtorch_cuda.so: cannot open shared object file` when importing `torchrec` | Default PyPI `torchrec` installed CUDA `fbgemm-gpu`, incompatible with TPU's `torch+cpu` wheel | Updated [setup_env.sh](infra/setup_env.sh) to install `fbgemm-gpu` from PyTorch's CPU wheel index (`--index-url .../whl/cpu`) + safe import guards | TorchRec `EmbeddingBagCollection` runs natively on TPU `v6e-1` (**78.2k samples/s**) |
| **3** | `OpenXLA e0102: RuntimeProgramInputMismatch` (`s64[0]` vs `s64[4096]`) under `torch.compile(backend="tpu")` | `torch_tpu 0.3.0` lowering bug in `aten._embedding_bag_backward` during Dynamo graph compilation | Engineered `tpu_gather` in [embeddings.py](src/sparsescale/models/embeddings.py): replaces `nn.EmbeddingBag` with mathematically identical `nn.Embedding + .sum(dim=1)` on TPU | Eliminates `e0102` backward mismatch for full-graph `torch.compile(backend="tpu")` |
| **4** | `TorchTpu/Performance/TcMalloc` glibc allocator contention warning | Multi-threaded host prefetching + PJRT dispatch contend on glibc `ptmalloc` locks | Installed `libgoogle-perftools4` and automated `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4` | Held host input stall to **0.4%** (`0.12 ms` avg batch wait) |
| **5** | Spot TPU stockouts, mid-run preemptions, and firewall-blocked TCP port 22 | High Spot `v6e` demand in US zones + local network blocks on certain GCE IP ranges | Built zero-SSH autonomous GCS startup job ([run_tpu_benchmark_job.sh](infra/run_tpu_benchmark_job.sh)) with `EXIT` traps streaming live logs & artifacts to GCS | Reliable unattended TPU runs with 60–70% Spot savings & automated cleanup |
| **6** | Broken Linux imports & bash `\r` errors when packaging from Windows | Windows `tarfile` wrote backslash paths, ignored nested `src/sparsescale/data/`, and used CRLF | Enforced POSIX `arcname`, top-level ignore rules, and [.gitattributes](.gitattributes) (`*.sh eol=lf`) | 100% reproducible Windows/macOS → Linux TPU deployment |
| **7** | Multi-chip `v6e-4` HBM imbalance (`1.341×`) & Zipfian hot-key skew | Naive Table-Wise placement packs giant tables onto Chip 0 | Implemented offline sharding planner ([sharding.py](src/sparsescale/engine/sharding.py)) + TorchRec `DistributedModelParallel` using hybrid `Table-Row-Wise` | Reduced HBM imbalance from **1.341× → 1.000×** (`7.11 GB` max/chip) |

---

## Complete Step-by-Step Tutorials

### Tutorial 1 — Local Testing & Verification (CPU / GPU, Zero Cloud Cost)

Run the entire validation pipeline on any laptop in ~2 minutes:

```bash
# 1. Clone and install in editable mode with dev dependencies
git clone https://github.com/mrmohammadalamin/SparseScale-TPU.git
cd SparseScale-TPU
pip install -e ".[dev]"

# 2. Run the automated pytest suite (data, Criteo Parquet, DLRM/DCNv2, metrics, sharding, reports)
python -m pytest -v
# Expected: 7 passed (0 warnings)

# 3. Verify strict numerical parity (forward logits, BCE loss, and gradients)
python scripts/verify_parity.py \
  --config configs/dlrm_synth_small.yaml \
  --device cpu \
  --exec-mode debug \
  --precision fp32
# Expected: Max Logit Diff: 0.000000 | Loss Diff: 0.000000 | Status: PASS

# 4. Simulate 4-chip TPU v6e-4 HBM sharding offline before provisioning cloud hardware
python scripts/plan_sharding.py \
  --config configs/dlrm_scale_v6e4.yaml \
  --chips 4 \
  --hbm-gb 31.25

# 5. Run a local benchmark sweep and generate Markdown report + Matplotlib chart
python scripts/benchmark_suite.py \
  --config configs/dlrm_synth_small.yaml \
  --device cpu \
  --modes eager defer_and_fuse compile \
  --precision fp32 \
  --steps 15 \
  --batch-size 128 \
  --output-dir reports/benchmarks/local_smoke
```

---

### Tutorial 2 — Provisioning Google Cloud TPU `v6e-1` & Co-Located GCS

> **Security Best Practice**: Never hardcode your GCP Project ID in scripts or commits. Always pass it via the `PROJECT_ID` environment variable or `gcloud config set project`.

#### Step 2.1: Authenticate & Set Your GCP Project
```bash
gcloud auth login
export PROJECT_ID="<YOUR_GCP_PROJECT_ID>"
gcloud config set project "${PROJECT_ID}"
```

#### Step 2.2: Provision Co-Located GCS Bucket + Spot TPU `v6e-1` VM
**Linux / macOS (Bash)**:
```bash
bash infra/provision_tpu.sh \
  --project "${PROJECT_ID}" \
  --name sparsescale-v6e-dev \
  --type v6e-1 \
  --zone europe-west4-a \
  --spot
```

**Windows (PowerShell)**:
```powershell
gcloud config set project <YOUR_GCP_PROJECT_ID>
.\infra\provision_tpu.ps1 -Name sparsescale-v6e-dev -Type v6e-1 -Zone europe-west4-a -Spot
```

#### Step 2.3: SSH with XProf / TensorBoard Port Forwarding & Install TPU Stack
```bash
gcloud compute tpus tpu-vm ssh sparsescale-v6e-dev \
  --zone=europe-west4-a \
  --project="${PROJECT_ID}" \
  -- -L 6006:localhost:6006

# Inside the TPU VM:
git clone https://github.com/mrmohammadalamin/SparseScale-TPU.git
cd SparseScale-TPU
bash infra/setup_env.sh
source ~/venv-tpu/bin/activate
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
```

*(Firewall-Proof Alternative: Upload your repo bundle to `gs://sparsescale-tpu-data-$PROJECT_ID/code/` and pass `--metadata=startup-script-url=gs://sparsescale-tpu-data-$PROJECT_ID/code/run_tpu_benchmark_job.sh` at VM creation to execute the entire benchmark suite autonomously with zero SSH!)*

---

### Tutorial 3 — Running Live TPU Parity, Execution-Mode Benchmarks & DCNv2

Inside your activated TPU `v6e-1` VM:

```bash
# 1. Confirm CPU-vs-TPU numerical parity (FP32 and BF16)
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision fp32
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision bf16

# 2. Benchmark TorchTPU execution modes (debug -> eager -> defer_and_fuse) with XProf enabled
python scripts/benchmark_suite.py \
  --config configs/dlrm_synth_small.yaml \
  --device tpu \
  --modes debug eager defer_and_fuse \
  --precision bf16 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --output-dir reports/benchmarks/v6e1_tpu_live

# 3. Run full-graph torch.compile(backend="tpu") with TPU-native tpu_gather embeddings
python scripts/train.py \
  --config configs/dlrm_synth_small.yaml \
  --experiment-name v6e1_dlrm_compile_bf16 \
  --device tpu \
  --exec-mode compile \
  --precision bf16 \
  --embedding-backend pytorch \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --output-json reports/benchmarks/v6e1_tpu_live/v6e1_dlrm_compile_bf16.json

# 4. Compare DLRM vs. Low-Rank DCNv2 (higher TensorCore 256x256 MXU arithmetic intensity)
python scripts/train.py \
  --config configs/dlrm_synth_small.yaml \
  --experiment-name v6e1_dcnv2_compile_bf16 \
  --device tpu \
  --exec-mode compile \
  --precision bf16 \
  --embedding-backend pytorch \
  --interaction dcnv2 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --output-json reports/benchmarks/v6e1_tpu_live/v6e1_dcnv2_compile_bf16.json
```

---

### Tutorial 4 — Inspecting XProf XPlane Traces (`.xplane.pb`) in TensorBoard

Launch TensorBoard on the TPU VM (accessible locally at `http://localhost:6006` via your SSH tunnel):

```bash
tensorboard --logdir /tmp/plugins/profile --port 6006 --bind_all
```

Key XProf diagnostics to check:
- **Overview Page**: Verify **Input Time < 1%** (`PrefetchDevicePipeline` + `libtcmalloc` achieved **0.4%**).
- **Trace Viewer**: Inspect overlapping Host KJT staging, Sparse embedding gathers, and TensorCore BF16 MLPs.
- **Utilization Viewer**: Monitor TensorCore MXU %, HBM bandwidth %, and OpenXLA compilation cache hit rate (**99.0%** measured).

---

### Tutorial 5 — Real Criteo Kaggle Dataset on GCS & Multi-Chip Scaling (`v6e-4`)

Convert raw Criteo TSV files once into fixed-schema Snappy Parquet shards and stream from your co-located GCS bucket:

```python
from sparsescale.config import load_config
from sparsescale.data.criteo_prep import preprocess_criteo_tsv_to_parquet

cfg = load_config("configs/dlrm_criteo_kaggle.yaml")
preprocess_criteo_tsv_to_parquet(
    input_tsv="./data/criteo_train.txt",
    output_dir="./data/criteo_kaggle_parquet",
    table_sizes=cfg.data.table_sizes,
    rows_per_shard=500_000,
)
```

```bash
gcloud storage cp -r ./data/criteo_kaggle_parquet "gs://sparsescale-tpu-data-${PROJECT_ID}/criteo_kaggle/"
python scripts/train.py --config configs/dlrm_criteo_kaggle.yaml --device tpu --exec-mode defer_and_fuse --precision bf16
```

---

### Tutorial 6 — Always Tear Down Idle TPU VMs (Cost Safety)

```bash
# Linux / macOS
bash infra/teardown_tpu.sh --project "${PROJECT_ID}" --name sparsescale-v6e-dev --zone europe-west4-a
```
```powershell
# Windows PowerShell
.\infra\teardown_tpu.ps1 -Name sparsescale-v6e-dev -Zone europe-west4-a
```

---

## Repository Structure

```text
SparseScale-TPU/
├── configs/                    # YAML configs (synth MVP, Criteo Kaggle, v6e-4 scale, DCNv2)
├── docs/
│   ├── index.html              # GitHub Pages interactive showcase portal
│   ├── interactive_mindmap.html# Animated SVG mindmap with Guided Tour & inspector
│   ├── architecture_diagram.html# Animated TPU v6e dataflow & 4-chip sharding simulator
│   ├── TUTORIAL.md             # Extended step-by-step developer guide
│   ├── CHALLENGES_SOLVED.md    # Detailed postmortems of all 7 live TPU challenges solved
│   └── SPRINT_SUBMISSION.md    # TPU Builder Sprint Open Track submission kit
├── infra/                      # GCP provisioning (Bash + PowerShell), setup_env, autonomous GCS runner, teardown
├── notebooks/                  # Reproducible walkthrough notebook
├── reports/benchmarks/         # Verified live TPU v6e-1 JSON metrics, Markdown reports, and charts
├── scripts/                    # CLI tools: train, benchmark_suite, verify_parity, plan_sharding
├── src/sparsescale/
│   ├── config.py               # Typed YAML config loader & TPU dimension alignment validator
│   ├── data/                   # Static KJT, Zipfian generator, Criteo Parquet/GCS, async prefetcher
│   ├── models/                 # DLRM, LowRankCrossNet (DCNv2), SparseCore/EBC/tpu_gather factory
│   ├── engine/                 # TorchTPU 0.3.0 runtime, ROC-AUC/LogLoss metrics, sharding, trainer
│   └── profiling/              # XProf + PyTorch Profiler hooks, Markdown & Matplotlib report generator
└── tests/                      # Automated pytest suite (7/7 passing, 0 warnings)
```
