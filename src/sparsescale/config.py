"""Typed configuration dataclasses and YAML loader for SparseScale-TPU."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import warnings
import yaml


@dataclass
class SparseCoreConfig:
    max_ids_per_partition: int = 256
    max_unique_ids_per_partition: int = 256
    fused_optimizer: str = "adagrad"  # adagrad | sgd | adam
    sparse_lr: float = 0.05


@dataclass
class DataConfig:
    dataset: str = "synthetic"  # synthetic | criteo_parquet
    data_dir: Optional[str] = None
    num_dense_features: int = 13
    num_sparse_features: int = 26
    table_sizes: List[int] = field(
        default_factory=lambda: [1024] * 26
    )
    pooling_factor: int = 1
    zipf_alpha: float = 1.05
    batch_size: int = 256
    num_train_steps: int = 50
    num_eval_steps: int = 10
    num_workers: int = 0
    prefetch_factor: int = 2
    static_shapes: bool = True


@dataclass
class ModelConfig:
    arch: str = "dlrm"  # dlrm | dlrm_dcnv2
    embedding_dim: int = 64
    embedding_backend: str = "auto"  # auto | sparsecore | ebc | pytorch
    bottom_mlp_dims: List[int] = field(default_factory=lambda: [256, 128, 64])
    top_mlp_dims: List[int] = field(default_factory=lambda: [256, 128, 1])
    interaction_type: str = "dot"  # dot | dcnv2
    dcn_num_layers: int = 3
    dcn_low_rank: int = 256
    sparsecore: SparseCoreConfig = field(default_factory=SparseCoreConfig)


@dataclass
class RuntimeConfig:
    device: str = "auto"  # auto | tpu | cuda | cpu
    exec_mode: str = "eager"  # debug | eager | defer_and_fuse | compile
    precision: str = "bf16"  # fp32 | bf16
    compile_cache_dir: str = "./compile_cache"
    sharding_strategy: str = "none"  # none | table_wise | row_wise | column_wise | table_row_wise


@dataclass
class TrainingConfig:
    dense_optimizer: str = "adamw"  # adamw | sgd
    dense_lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    log_every: int = 10
    eval_every: int = 25
    checkpoint_dir: str = "./checkpoints/default"


@dataclass
class ProfilingConfig:
    enabled: bool = False
    trace_dir: str = "./xprof_logs/default"
    warmup_steps: int = 5
    active_steps: int = 5
    use_xprof: bool = True
    use_pytorch_profiler: bool = True


@dataclass
class ExperimentConfig:
    experiment_name: str = "sparsescale_exp"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)

    def validate(self) -> None:
        if len(self.data.table_sizes) != self.data.num_sparse_features:
            raise ValueError(
                f"len(table_sizes)={len(self.data.table_sizes)} must match "
                f"num_sparse_features={self.data.num_sparse_features}"
            )
        if self.model.bottom_mlp_dims[-1] != self.model.embedding_dim:
            raise ValueError(
                f"bottom_mlp_dims[-1] ({self.model.bottom_mlp_dims[-1]}) must equal "
                f"embedding_dim ({self.model.embedding_dim}) for DLRM interaction."
            )
        if self.model.top_mlp_dims[-1] != 1:
            raise ValueError("top_mlp_dims[-1] must be 1 for binary CTR logits.")
        if self.model.embedding_dim % 32 != 0:
            warnings.warn(
                f"embedding_dim={self.model.embedding_dim} is not a multiple of 32; "
                "align to 64 or 128 for optimal TPU MXU and SparseCore tile utilization.",
                stacklevel=2,
            )
        if self.runtime.exec_mode not in {"debug", "eager", "defer_and_fuse", "compile"}:
            raise ValueError(f"Unsupported exec_mode: {self.runtime.exec_mode}")
        if self.runtime.precision not in {"fp32", "bf16"}:
            raise ValueError(f"Unsupported precision: {self.runtime.precision}")


def _merge_dataclass(cls: type, raw: Optional[Dict[str, Any]]) -> Any:
    if raw is None:
        return cls()
    kwargs = dict(raw)
    if cls is ModelConfig and "sparsecore" in kwargs and isinstance(kwargs["sparsecore"], dict):
        kwargs["sparsecore"] = SparseCoreConfig(**kwargs["sparsecore"])
    return cls(**kwargs)


def load_config(path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file with optional dotted-key overrides."""
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    if overrides:
        for dotted_key, value in overrides.items():
            parts = dotted_key.split(".")
            cursor = raw
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = value

    cfg = ExperimentConfig(
        experiment_name=raw.get("experiment_name", Path(path).stem),
        seed=int(raw.get("seed", 42)),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        training=_merge_dataclass(TrainingConfig, raw.get("training")),
        profiling=_merge_dataclass(ProfilingConfig, raw.get("profiling")),
    )
    cfg.validate()
    return cfg
