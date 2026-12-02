#!/usr/bin/env bash
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
BUCKET="${BUCKET:-gs://sparsescale-tpu-data-${PROJECT_ID}}"
WORKDIR="/opt/sparsescale"
OUTDIR="${WORKDIR}/reports/benchmarks/v6e1_tpu_live"

if [[ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
fi
source "${WORKDIR}/venv-tpu/bin/activate"
cd "${WORKDIR}"
mkdir -p "${OUTDIR}/xplane"

echo "=== [1/3] Running Static-Shape DLRM across TorchTPU modes (eager / defer_and_fuse / compile + BF16) on TPU v6e-1 ==="
for MODE in eager defer_and_fuse compile; do
  echo ">>> Static-shape PyTorch EmbeddingBag on TPU v6e-1: mode=${MODE}, batch=4096"
  python scripts/train.py \
    --config configs/dlrm_synth_small.yaml \
    --experiment-name "v6e1_dlrm_${MODE}_bf16" \
    --device tpu \
    --exec-mode "${MODE}" \
    --precision bf16 \
    --embedding-backend pytorch \
    --steps 60 \
    --batch-size 4096 \
    --profile \
    --no-checkpoint \
    --output-json "${OUTDIR}/v6e1_dlrm_${MODE}_bf16.json"
done

echo "=== [2/3] Running DLRM-DCNv2 (compile + BF16, batch=4096) on TPU v6e-1 ==="
python scripts/train.py \
  --config configs/dlrm_synth_small.yaml \
  --experiment-name "v6e1_dcnv2_compile_bf16" \
  --device tpu \
  --exec-mode compile \
  --precision bf16 \
  --embedding-backend pytorch \
  --interaction dcnv2 \
  --steps 60 \
  --batch-size 4096 \
  --profile \
  --no-checkpoint \
  --output-json "${OUTDIR}/v6e1_dcnv2_compile_bf16.json"

echo "=== [3/3] Collecting XProf XPlane traces & generating combined live TPU v6e-1 report ==="
find /tmp/plugins/profile -name "*.xplane.pb" -exec cp {} "${OUTDIR}/xplane/" \; 2>/dev/null || true

python - <<'PY'
from sparsescale.profiling.report_gen import generate_benchmark_report, load_results_from_dir
out_dir = "/opt/sparsescale/reports/benchmarks/v6e1_tpu_live"
results = load_results_from_dir(out_dir)
report_md, chart_png = generate_benchmark_report(
    results, out_dir, title="SparseScale-TPU Live Google Cloud TPU v6e-1 (Trillium) Benchmark Report"
)
print("Combined report written:", report_md, chart_png)
print(report_md.read_text(encoding="utf-8"))
PY

gcloud storage cp -r "${OUTDIR}" "${BUCKET}/results/"
echo "=== LIVE TPU v6e-1 COMPILE & DCNv2 SUITE COMPLETE ==="
