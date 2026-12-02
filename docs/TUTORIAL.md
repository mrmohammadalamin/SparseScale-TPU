# SparseScale-TPU — Step-by-Step Testing & Deployment Tutorial

This step-by-step guide walks through **local testing (zero cloud cost)**, **live Google Cloud TPU `v6e-1` deployment**, **TorchTPU execution-mode benchmarking**, **XProf trace analysis**, and **multi-chip `v6e-4` scaling**.

---

## Part 1 — Local Verification & Testing (CPU / GPU, 2 Minutes)

Run these commands on any Windows, macOS, or Linux machine to verify the entire pipeline before provisioning cloud hardware.

### Step 1.1: Install Dependencies
```bash
git clone https://github.com/<your-username>/SparseScale-TPU.git
cd SparseScale-TPU
pip install -e ".[dev]"
```

### Step 1.2: Run the Automated Test Suite (`pytest`)
Validates Zipfian power-law skew, static-shape `KeyedJaggedTensor` invariants, Criteo TSV→Parquet round-trip preprocessing, async prefetching, exact Mann-Whitney ROC-AUC / LogLoss / Calibration math, TorchTPU mode toggles, multi-chip HBM sharding, DLRM & DCNv2 training, checkpointing, and report generation:
```bash
python -m pytest -v
```
Expected result: **`7 passed`** with **0 warnings**.

### Step 1.3: Verify Numerical Parity (`verify_parity.py`)
Confirms forward logits, BCE loss, and Bottom MLP gradients match the CPU FP32 reference:
```bash
python scripts/verify_parity.py \
  --config configs/dlrm_synth_small.yaml \
  --device cpu \
  --exec-mode debug \
  --precision fp32
```
Expected result: `Max Logit Diff: 0.000000`, `Loss Diff: 0.000000`, `Status: PASS`.

### Step 1.4: Plan Multi-Chip TPU `v6e-4` Embedding Sharding Offline
Before paying for a 4-chip slice, simulate a **28.45 GB** embedding workload across 4 × 31.25 GiB HBM chips:
```bash
python scripts/plan_sharding.py \
  --config configs/dlrm_scale_v6e4.yaml \
  --chips 4 \
  --hbm-gb 31.25
```
Compare `table_wise` (`1.341×` imbalance, 9.54 GB max chip) against `table_row_wise` (`1.000×` balanced, 7.11 GB max chip).

### Step 1.5: Run a Quick Local Benchmark & Report Smoke Test
```bash
python scripts/benchmark_suite.py \
  --config configs/dlrm_synth_small.yaml \
  --device cpu \
  --modes eager defer_and_fuse compile \
  --precision fp32 \
  --steps 15 \
  --batch-size 128 \
  --output-dir reports/benchmarks/local_smoke
```
Outputs `benchmark_report.md` and `throughput_latency_comparison.png` in `reports/benchmarks/local_smoke/`.

---

## Part 2 — Provisioning Google Cloud TPU `v6e-1` (Trillium)

> **Why TPU `v6e` instead of `v5e`?** TPU `v5e` has **no SparseCores**. TPU `v6e` (Trillium) pairs **2× 3rd-gen SparseCores** with **2× 256×256 MXUs (918 TFLOPs BF16)** and **32 GB HBM @ 1.64 TB/s**.

### Option A — Interactive TPU VM (Windows PowerShell or Linux/macOS Bash)
```powershell
# Windows PowerShell
.\infra\provision_tpu.ps1 -ProjectId <YOUR_GCP_PROJECT_ID> -Name sparsescale-v6e-dev -Type v6e-1 -Zone europe-west4-a -Spot
```
```bash
# Linux / macOS
export PROJECT_ID="<YOUR_GCP_PROJECT_ID>"
bash infra/provision_tpu.sh --name sparsescale-v6e-dev --type v6e-1 --zone europe-west4-a --spot
```

### Option B — Zero-SSH Autonomous GCS Startup Job (Firewall-Proof)
If local WiFi/corporate firewalls block outbound TCP port 22, pass the autonomous runner script directly at boot:
```bash
gcloud compute tpus tpu-vm create sparsescale-v6e-bench \
  --project=<YOUR_GCP_PROJECT_ID> \
  --zone=europe-west4-a \
  --accelerator-type=v6e-1 \
  --version=v6e-ubuntu-2404 \
  --spot \
  --metadata=startup-script-url=gs://sparsescale-tpu-data-<YOUR_GCP_PROJECT_ID>/code/run_tpu_benchmark_job.sh
```
Monitor live progress from anywhere via GCS:
```bash
gcloud storage cat gs://sparsescale-tpu-data-<YOUR_GCP_PROJECT_ID>/results/STATUS.txt
gcloud storage cat gs://sparsescale-tpu-data-<YOUR_GCP_PROJECT_ID>/results/live.log
```

---

## Part 3 — TPU VM Environment Setup (`TorchTPU 0.3.0` + `TorchRec` + `XProf`)

Connect with TensorBoard/XProf port forwarding (`6006`):
```bash
gcloud compute tpus tpu-vm ssh sparsescale-v6e-dev \
  --zone=europe-west4-a \
  --project=<YOUR_GCP_PROJECT_ID> \
  -- -L 6006:localhost:6006
```

Inside the TPU VM, install the verified stack (`torch_tpu 0.3.0`, `libtpu 0.0.54`, CPU `fbgemm-gpu`, `torchrec`, `xprof`, `libtcmalloc`):
```bash
bash infra/setup_env.sh
source ~/venv-tpu/bin/activate
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
```

Verify live hardware properties:
```python
from sparsescale.engine.runtime import detect_tpu_capabilities
print(detect_tpu_capabilities())
# {'tpu_available': True, 'tpu_properties': {'name': 'TPU v6e', 'hbm_gb_per_chip': 32.0,
#  'bf16_tflops_per_chip': 918.0, 'sparse_cores_per_device': 2, 'sparse_core_simd_width': 8}}
```

---

## Part 4 — Live TPU Parity & TorchTPU Execution-Mode Benchmarks

### Step 4.1: Verify CPU-vs-TPU Numerical Parity (FP32 & BF16)
```bash
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision fp32
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision bf16
```
Verified on `TPU v6e-1`: FP32 max logit diff = **`0.000049`**, BF16 max logit diff = **`0.000282`** (both **PASS**).

### Step 4.2: Run the Execution-Mode Benchmark Ladder + XProf
```bash
# 1. TorchRec EBC across Debug -> Eager -> DeferAndFuse
python scripts/benchmark_suite.py \
  --config configs/dlrm_synth_small.yaml \
  --device tpu \
  --modes debug eager defer_and_fuse \
  --precision bf16 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --output-dir reports/benchmarks/v6e1_tpu_live

# 2. TPU-native Static Gather (tpu_gather) with Full-Graph torch.compile(backend="tpu")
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

# 3. Advanced DLRM-DCNv2 (Low-Rank CrossNet for balanced 256x256 MXU utilization)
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

## Part 5 — Inspecting XProf & PyTorch Profiler Traces

Launch TensorBoard with the XProf profile plugin on the TPU VM (forwarded to `http://localhost:6006`):
```bash
tensorboard --logdir /tmp/plugins/profile --port 6006 --bind_all
```
What to inspect in the **Profile** tab:
1. **Overview Page**: Confirm **Input Time < 1%** (our async prefetch pipeline achieved **0.4%** input stall!).
2. **Trace Viewer**: Verify overlap between Host KJT staging, Sparse embedding gathers, and TensorCore BF16 MLPs.
3. **Utilization Viewer**: Check TensorCore MXU % vs. HBM bandwidth % and verify compilation cache hits (**98.7%–99.0%** measured).

---

## Part 6 — Real Criteo Kaggle Parquet Pipeline (GCS)

Preprocess raw Criteo TSV once into Snappy Parquet shards and upload to your co-located GCS bucket:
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
Upload to GCS and train directly from `gs://`:
```bash
gcloud storage cp -r ./data/criteo_kaggle_parquet gs://sparsescale-tpu-data-<YOUR_GCP_PROJECT_ID>/criteo_kaggle/
python scripts/train.py --config configs/dlrm_criteo_kaggle.yaml --device tpu --exec-mode defer_and_fuse --precision bf16
```

---

## Part 7 — Cost-Safe Teardown (Always Run After Benchmarking!)

```powershell
# Windows PowerShell
.\infra\teardown_tpu.ps1 -ProjectId <YOUR_GCP_PROJECT_ID> -Name sparsescale-v6e-dev -Zone europe-west4-a
```
```bash
# Direct gcloud command
gcloud compute tpus tpu-vm delete sparsescale-v6e-dev --zone=europe-west4-a --project=<YOUR_GCP_PROJECT_ID> --quiet
```
