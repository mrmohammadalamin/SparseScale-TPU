#!/usr/bin/env bash
# ==============================================================================
# SparseScale-TPU: Google Cloud TPU VM & Co-located GCS Provisioning Script
# ==============================================================================
# Usage:
#   export PROJECT_ID="your-gcp-project"
#   ./infra/provision_tpu.sh --name sparsescale-v6e-dev --type v6e-1 --zone us-east5-b --spot
#   ./infra/provision_tpu.sh --name sparsescale-v6e-4   --type v6e-4 --zone us-east5-b --spot
#
# Notes:
#   - TPU v6e (Trillium) and TPU v5p feature hardware SparseCores.
#   - TPU v5e does NOT have SparseCores (use only for SparseCore-off ablation).
#   - GCS bucket is automatically created in the same region as ZONE to avoid egress.
# ==============================================================================

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
TPU_NAME="sparsescale-v6e-dev"
ACCELERATOR_TYPE="v6e-1"
ZONE="us-east5-b"
RUNTIME_VERSION="v6e-ubuntu-2404"
USE_SPOT="true"
BUCKET_NAME=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="$2"; shift 2 ;;
    --name) TPU_NAME="$2"; shift 2 ;;
    --type) ACCELERATOR_TYPE="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --runtime) RUNTIME_VERSION="$2"; shift 2 ;;
    --bucket) BUCKET_NAME="$2"; shift 2 ;;
    --on-demand) USE_SPOT="false"; shift ;;
    --spot) USE_SPOT="true"; shift ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: PROJECT_ID is not set. Run 'gcloud config set project <ID>' or pass --project."
  exit 1
fi

REGION="${ZONE%-*}"
BUCKET_NAME="${BUCKET_NAME:-sparsescale-tpu-data-${PROJECT_ID}}"

if [[ "${ACCELERATOR_TYPE}" == v5e* ]]; then
  echo "WARNING: TPU v5e does NOT include hardware SparseCores. Use v6e-* or v5p-* for SparseCore benchmarks."
fi

echo "=== SparseScale-TPU Provisioning Summary ==="
echo "  Project          : ${PROJECT_ID}"
echo "  Zone / Region    : ${ZONE} (${REGION})"
echo "  TPU Name         : ${TPU_NAME}"
echo "  Accelerator Type : ${ACCELERATOR_TYPE}"
echo "  Runtime Version  : ${RUNTIME_VERSION}"
echo "  Spot Instance    : ${USE_SPOT}"
echo "  GCS Bucket       : gs://${BUCKET_NAME}"
echo "============================================"

echo "[1/3] Enabling required GCP APIs (tpu, storage)..."
gcloud services enable tpu.googleapis.com storage.googleapis.com --project="${PROJECT_ID}"

echo "[2/3] Ensuring co-located GCS bucket gs://${BUCKET_NAME} in ${REGION}..."
if ! gcloud storage buckets describe "gs://${BUCKET_NAME}" --project="${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="${PROJECT_ID}" \
    --location="${REGION}" \
    --uniform-bucket-level-access
  echo "  Created gs://${BUCKET_NAME}"
else
  echo "  Bucket gs://${BUCKET_NAME} already exists."
fi

echo "[3/3] Creating Cloud TPU VM via Queued Resources..."
SPOT_FLAG=""
if [[ "${USE_SPOT}" == "true" ]]; then
  SPOT_FLAG="--spot"
fi

gcloud compute tpus queued-resources create "${TPU_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --node-id="${TPU_NAME}" \
  --accelerator-type="${ACCELERATOR_TYPE}" \
  --runtime-version="${RUNTIME_VERSION}" \
  ${SPOT_FLAG}

echo ""
echo "Queued resource '${TPU_NAME}' submitted. Check provisioning status with:"
echo "  gcloud compute tpus queued-resources describe ${TPU_NAME} --zone=${ZONE}"
echo ""
echo "Once ACTIVE, connect with SSH + TensorBoard/XProf port forwarding:"
echo "  gcloud compute tpus tpu-vm ssh ${TPU_NAME} --zone=${ZONE} -- -L 6006:localhost:6006"
