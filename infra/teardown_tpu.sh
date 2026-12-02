#!/usr/bin/env bash
# ==============================================================================
# SparseScale-TPU: Safe TPU Teardown Script (Prevents Idle TPU Spend)
# ==============================================================================
# Usage:
#   ./infra/teardown_tpu.sh --name sparsescale-v6e-dev --zone us-east5-b
# ==============================================================================

set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null || true)}"
TPU_NAME="sparsescale-v6e-dev"
ZONE="us-east5-b"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --project) PROJECT_ID="$2"; shift 2 ;;
    --name) TPU_NAME="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

echo "Deleting TPU Queued Resource (and underlying TPU VM): ${TPU_NAME} in ${ZONE}..."
gcloud compute tpus queued-resources delete "${TPU_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --force \
  --quiet

echo "Done. Verify no active TPU nodes remain:"
gcloud compute tpus tpu-vm list --project="${PROJECT_ID}" --zone="${ZONE}"
