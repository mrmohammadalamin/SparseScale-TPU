#!/usr/bin/env bash
# ==============================================================================
# SparseScale-TPU: Cloud TPU VM Environment Setup Script (v6e / v5p / v5e)
# ==============================================================================
# Run this script INSIDE the provisioned Cloud TPU VM after cloning/unpacking.
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$HOME/venv-tpu}"

echo "=== Setting up SparseScale-TPU environment on TPU VM ==="
python3 --version

if ! python3 -m venv --help >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3-venv python3.12-venv >/dev/null 2>&1 || sudo apt-get install -y -qq python3-venv >/dev/null
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"
pip install -q --upgrade pip wheel setuptools

echo "[1/4] Installing PyTorch (CPU wheel index) + native TorchTPU (torch_tpu)..."
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu

echo "[2/4] Installing TorchRec (CPU FBGEMM wheel — no CUDA), XProf, GCS, and project dependencies..."
pip uninstall -y fbgemm-gpu fbgemm-gpu-cpu >/dev/null 2>&1 || true
pip install --force-reinstall fbgemm-gpu --index-url https://download.pytorch.org/whl/cpu || pip install fbgemm-gpu-cpu --extra-index-url https://download.pytorch.org/whl/cpu || true
pip install --no-deps torchrec || pip install torchrec --extra-index-url https://download.pytorch.org/whl/cpu || true
pip install torchmetrics pyyaml pyarrow matplotlib pytest gcsfs fsspec
pip install tensorboard tensorboard-plugin-profile xprof || echo "NOTE: Optional xprof/tensorboard package skipped; continuing."

echo "[3/4] Installing SparseScale-TPU in editable mode..."
cd "${REPO_DIR}"
pip install --no-deps -e .

echo "[4/4] Running TorchTPU & SparseCore hardware verification..."
python3 - <<'PY'
import torch
import torch_tpu
from sparsescale.engine.runtime import detect_tpu_capabilities

print("PyTorch version  :", torch.__version__)
print("TorchTPU module  :", getattr(torch_tpu, "__version__", "installed"))
caps = detect_tpu_capabilities()
print("Capabilities     :", caps)

device = torch.device(caps["recommended_device"])
x = torch.randn(256, 256, dtype=torch.bfloat16, device=device)
y = x @ x.T
print(f"Smoke matmul OK on {device}: shape={tuple(y.shape)}, mean={y.float().mean().item():.4f}")

try:
    from torchrec.experimental.torch_tpu import (
        SparseCoreEmbeddingConfig,
        SparseCoreFusedEmbeddingBagCollection,
    )
    print("TorchRec TPU SparseCore API: AVAILABLE")
except Exception as e:
    print("TorchRec TPU SparseCore API check:", repr(e))
PY

echo ""
echo "Setup complete! Activate anytime with:"
echo "  source ${VENV_DIR}/bin/activate"
