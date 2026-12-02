#!/usr/bin/env python3
"""Unified CLI entrypoint for training and profiling SparseScale-TPU DLRM/DCNv2 models."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsescale.cli import train_main

if __name__ == "__main__":
    raise SystemExit(train_main())
