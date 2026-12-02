#!/usr/bin/env bash
# ==============================================================================
# SparseScale-TPU: Autonomous Cloud TPU Startup Job (Zero-SSH / GCS-Backed)
# ==============================================================================
# Passed via --metadata=startup-script-url=gs://.../code/run_tpu_benchmark_job.sh
# Runs setup, hardware verification, parity checks, TorchTPU mode benchmarks,
# DCNv2 comparison, and XProf capture, syncing live logs & artifacts to GCS.
# ==============================================================================

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
BUCKET="${BUCKET:-gs://sparsescale-tpu-data-${PROJECT_ID}}"
WORKDIR="/opt/sparsescale"
LOGFILE="/tmp/sparsescale_job.log"

mkdir -p "${WORKDIR}"
exec > >(tee -a "${LOGFILE}") 2>&1

sync_log() {
  gcloud storage cp "${LOGFILE}" "${BUCKET}/results/live.log" >/dev/null 2>&1 || true
}

on_exit() {
  local rc=$?
  echo "=== JOB EXIT CODE: ${rc} ($(date -u)) ==="
  echo "EXIT_CODE=${rc} TIMESTAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/STATUS.txt
  sync_log
  gcloud storage cp /tmp/STATUS.txt "${BUCKET}/results/STATUS.txt" >/dev/null 2>&1 || true
}
trap on_exit EXIT

echo "=== SparseScale-TPU Autonomous Job Started: $(date -u) ==="
echo "RUNNING $(date -u +%Y-%m-%dT%H:%M:%SZ)" > /tmp/STATUS.txt
gcloud storage cp /tmp/STATUS.txt "${BUCKET}/results/STATUS.txt" || true
sync_log

echo "[Phase 1/5] Downloading SparseScale-TPU bundle from GCS..."
gcloud storage cp "${BUCKET}/code/sparsescale_bundle.tar.gz" "${WORKDIR}/sparsescale_bundle.tar.gz"
tar -xzf "${WORKDIR}/sparsescale_bundle.tar.gz" -C "${WORKDIR}"
gcloud storage cp "${BUCKET}/code/setup_env.sh" "${WORKDIR}/infra/setup_env.sh"
chmod +x "${WORKDIR}/infra/setup_env.sh"
sync_log

echo "[Phase 2/5] Installing PyTorch + TorchTPU + TorchRec + XProf + tcmalloc..."
sudo apt-get update -qq && sudo apt-get install -y -qq libgoogle-perftools4 >/dev/null 2>&1 || true
if [[ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
  echo "Preloaded tcmalloc: ${LD_PRELOAD}"
fi
export VENV_DIR="${WORKDIR}/venv-tpu"
bash "${WORKDIR}/infra/setup_env.sh"
source "${VENV_DIR}/bin/activate"
cd "${WORKDIR}"
sync_log

echo "[Phase 3/5] Running pytest suite & CPU-vs-TPU Numerical Parity checks..."
pytest -v
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision fp32
python scripts/verify_parity.py --config configs/dlrm_synth_small.yaml --device tpu --exec-mode debug --precision bf16
sync_log

echo "[Phase 4/5] Running TorchTPU Execution-Mode Benchmark Suite (debug/eager/defer_and_fuse/compile + BF16 + XProf)..."
rm -rf "${WORKDIR}/reports/benchmarks/v6e1_tpu_live"
python scripts/benchmark_suite.py \
  --config configs/dlrm_synth_small.yaml \
  --device tpu \
  --modes debug eager defer_and_fuse compile \
  --precision bf16 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --output-dir "${WORKDIR}/reports/benchmarks/v6e1_tpu_live"
sync_log

echo "[Phase 5/5] Running Embedding Backend & DLRM-DCNv2 Comparison on TPU v6e-1 & Uploading to GCS..."
python scripts/train.py \
  --config configs/dlrm_synth_small.yaml \
  --experiment-name bench_pytorch_compile_bf16 \
  --device tpu \
  --exec-mode compile \
  --precision bf16 \
  --embedding-backend pytorch \
  --steps 60 \
  --batch-size 4096 \
  --no-checkpoint \
  --output-json "${WORKDIR}/reports/benchmarks/v6e1_tpu_live/bench_pytorch_compile_bf16.json" || echo "NOTE: pytorch embedding ablation error; continuing."

python scripts/train.py \
  --config configs/dlrm_synth_small.yaml \
  --experiment-name bench_dcnv2_compile_bf16 \
  --device tpu \
  --exec-mode compile \
  --precision bf16 \
  --interaction dcnv2 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --no-checkpoint \
  --output-json "${WORKDIR}/reports/benchmarks/v6e1_tpu_live/bench_dcnv2_compile_bf16.json" || echo "NOTE: dcnv2 run encountered error; continuing."

python - <<'PY'
from sparsescale.profiling.report_gen import generate_benchmark_report, load_results_from_dir
out_dir = "/opt/sparsescale/reports/benchmarks/v6e1_tpu_live"
results = load_results_from_dir(out_dir)
report_md, chart_png = generate_benchmark_report(
    results, out_dir, title="SparseScale-TPU Live Google Cloud TPU v6e-1 (Trillium) Benchmark Report"
)
print("Regenerated combined report:", report_md, chart_png)
PY

gcloud storage cp -r "${WORKDIR}/reports/benchmarks/v6e1_tpu_live" "${BUCKET}/results/"
echo "=== SparseScale-TPU Autonomous Job Completed Successfully: $(date -u) ==="
