"""Multi-chip TPU embedding sharding planner (Table-Wise, Row-Wise, Column-Wise, TWRW).

Provides:
  1. Offline HBM capacity & load-balance sharding planner (`estimate_sharding_plan`)
     so engineers can validate v6e-4 / v6e-8 / v5p-8 sharding layouts before provisioning.
  2. Live TorchRec DistributedModelParallel + EmbeddingShardingPlanner integration when
     running multi-chip distributed training (`world_size > 1`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import warnings
import torch
import torch.nn as nn


@dataclass
class ShardingPlanSummary:
    strategy: str
    num_chips: int
    hbm_per_chip_gb: float
    total_embedding_gb: float
    per_chip_memory_gb: List[float]
    max_chip_memory_gb: float
    load_imbalance_ratio: float  # max / mean (1.0 = perfectly balanced)
    fits_in_hbm: bool
    table_assignments: Dict[str, str]


def estimate_sharding_plan(
    table_sizes: List[int],
    embedding_dim: int,
    num_chips: int = 4,
    strategy: str = "table_row_wise",
    hbm_per_chip_gb: float = 31.25,  # TPU v6e usable HBM per chip
    bytes_per_param: int = 8,  # FP32 weight (4B) + AdaGrad accumulator (4B)
    row_wise_threshold_rows: int = 200_000,
) -> ShardingPlanSummary:
    """Compute a deterministic multi-chip HBM placement plan & load-imbalance report.

    Strategies:
      - table_wise     : Greedy LPT bin-packing placing each full table on one chip.
      - row_wise       : Splits every table's rows evenly across all chips (best for hot-key skew).
      - column_wise    : Splits embedding_dim across chips (useful when D >= 128).
      - table_row_wise : Large tables (>= threshold) are row-wise sharded across all chips;
                         small tables are table-wise packed onto the least-loaded chip.
    """
    if num_chips < 1:
        raise ValueError("num_chips must be >= 1")
    if strategy not in {"none", "table_wise", "row_wise", "column_wise", "table_row_wise"}:
        raise ValueError(f"Unsupported sharding strategy: {strategy}")

    chip_bytes = [0.0 for _ in range(num_chips)]
    assignments: Dict[str, str] = {}

    indexed_tables = sorted(
        [(i, rows, rows * embedding_dim * bytes_per_param) for i, rows in enumerate(table_sizes)],
        key=lambda item: item[2],
        reverse=True,
    )

    for idx, rows, mem_bytes in indexed_tables:
        tname = f"cat_{idx}"
        if strategy == "none" or num_chips == 1:
            chip_bytes[0] += mem_bytes
            assignments[tname] = "TW -> chip[0]"
        elif strategy == "row_wise":
            share = mem_bytes / num_chips
            for c in range(num_chips):
                chip_bytes[c] += share
            assignments[tname] = f"RW -> chips[0..{num_chips - 1}]"
        elif strategy == "column_wise":
            share = mem_bytes / num_chips
            for c in range(num_chips):
                chip_bytes[c] += share
            assignments[tname] = f"CW -> chips[0..{num_chips - 1}]"
        elif strategy == "table_wise":
            target = min(range(num_chips), key=lambda c: chip_bytes[c])
            chip_bytes[target] += mem_bytes
            assignments[tname] = f"TW -> chip[{target}]"
        elif strategy == "table_row_wise":
            if rows >= row_wise_threshold_rows:
                share = mem_bytes / num_chips
                for c in range(num_chips):
                    chip_bytes[c] += share
                assignments[tname] = f"RW -> chips[0..{num_chips - 1}]"
            else:
                target = min(range(num_chips), key=lambda c: chip_bytes[c])
                chip_bytes[target] += mem_bytes
                assignments[tname] = f"TW -> chip[{target}]"

    per_chip_gb = [round(b / (1024**3), 4) for b in chip_bytes]
    total_gb = round(sum(per_chip_gb), 4)
    max_gb = max(per_chip_gb) if per_chip_gb else 0.0
    mean_gb = (sum(per_chip_gb) / num_chips) if num_chips > 0 else 0.0
    imbalance = round(max_gb / mean_gb, 4) if mean_gb > 0 else 1.0
    # Leave ~25% headroom for activations, gradients, and OpenXLA buffers
    fits = max_gb <= (hbm_per_chip_gb * 0.75)

    return ShardingPlanSummary(
        strategy=strategy,
        num_chips=num_chips,
        hbm_per_chip_gb=hbm_per_chip_gb,
        total_embedding_gb=total_gb,
        per_chip_memory_gb=per_chip_gb,
        max_chip_memory_gb=max_gb,
        load_imbalance_ratio=imbalance,
        fits_in_hbm=fits,
        table_assignments=assignments,
    )


def apply_sharding_if_distributed(
    model: nn.Module,
    device: torch.device,
    strategy: str,
    world_size: int,
) -> nn.Module:
    """Wrap model in TorchRec DistributedModelParallel when running across multiple chips."""
    if strategy == "none" or world_size <= 1:
        return model

    if not torch.distributed.is_initialized():
        warnings.warn(
            f"sharding_strategy='{strategy}' requested with world_size={world_size}, "
            "but torch.distributed is not initialized. Continuing single-device.",
            stacklevel=2,
        )
        return model

    try:
        from torchrec.distributed.model_parallel import DistributedModelParallel
        from torchrec.distributed.planner import EmbeddingShardingPlanner, Topology
        from torchrec.distributed.planner.enumerators import EmbeddingEnumerator
        from torchrec.distributed.planner.shard_estimators import EmbeddingPerfEstimator

        topology = Topology(
            world_size=world_size,
            compute_device=device.type,
        )
        planner = EmbeddingShardingPlanner(
            topology=topology,
            enumerator=EmbeddingEnumerator(
                topology=topology,
                estimator=[EmbeddingPerfEstimator(topology=topology)],
            ),
        )
        plan = planner.collective_plan(model, [], torch.distributed.group.WORLD)
        return DistributedModelParallel(
            module=model,
            device=device,
            plan=plan,
        )
    except Exception as exc:  # pragma: no cover
        warnings.warn(
            f"TorchRec DistributedModelParallel setup skipped ({exc}); using unsharded model.",
            stacklevel=2,
        )
        return model
