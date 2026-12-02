#!/usr/bin/env python3
"""Offline multi-chip TPU HBM embedding sharding planner (v6e-4, v6e-8, v5p-8)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsescale.config import load_config
from sparsescale.engine.sharding import estimate_sharding_plan


def main() -> int:
    p = argparse.ArgumentParser(description="Compare TPU multi-chip embedding sharding strategies")
    p.add_argument("--config", type=str, default="configs/dlrm_scale_v6e4.yaml")
    p.add_argument("--chips", type=int, default=4, help="Number of TPU chips (e.g. 1, 4, 8)")
    p.add_argument("--hbm-gb", type=float, default=31.25, help="Usable HBM per chip (v6e=31.25, v5p=95.0, v5e=16.0)")
    args = p.parse_args()

    cfg = load_config(args.config)
    print(f"=== Sharding Plan Comparison for {cfg.experiment_name} ({args.chips} chips x {args.hbm_gb} GiB HBM) ===")
    print(f"{'Strategy':<16} | {'Total GB':>9} | {'Max Chip GB':>11} | {'Imbalance':>9} | {'Fits HBM':>8} | Per-Chip GB")
    print("-" * 92)
    for strat in ("table_wise", "row_wise", "column_wise", "table_row_wise"):
        plan = estimate_sharding_plan(
            table_sizes=cfg.data.table_sizes,
            embedding_dim=cfg.model.embedding_dim,
            num_chips=args.chips,
            strategy=strat,
            hbm_per_chip_gb=args.hbm_gb,
        )
        print(
            f"{plan.strategy:<16} | {plan.total_embedding_gb:>9.3f} | "
            f"{plan.max_chip_memory_gb:>11.3f} | {plan.load_imbalance_ratio:>8.3f}x | "
            f"{'YES' if plan.fits_in_hbm else 'NO':>8} | {plan.per_chip_memory_gb}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
