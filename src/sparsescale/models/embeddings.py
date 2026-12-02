"""Unified embedding backend factory: TPU SparseCore, TorchRec EBC, and Pure PyTorch.

Allows A/B benchmarking of:
  1. `sparsecore`: torchrec.experimental.torch_tpu.SparseCoreFusedEmbeddingBagCollection
     (hardware-accelerated gather/scatter + fused sparse optimizer on TPU v6e / v5p / v7).
  2. `ebc`: standard torchrec.EmbeddingBagCollection (TensorCore / generic gather baseline).
  3. `pytorch`: vectorized nn.ModuleList[nn.EmbeddingBag] (works identically on CPU/GPU/TPU
     when TorchRec is unavailable or for strict numerical parity checks).
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Dict, List, Optional, Tuple
import warnings
import torch
import torch.nn as nn

from sparsescale.config import SparseCoreConfig
from sparsescale.data.batch import StaticKeyedJaggedTensor


@dataclass
class EmbeddingBackendInfo:
    requested_backend: str
    active_backend: str
    uses_torchrec_kjt: bool
    uses_fused_sparse_optimizer: bool
    num_tables: int
    total_rows: int
    embedding_dim: int

    @property
    def estimated_fp32_gb(self) -> float:
        return (self.total_rows * self.embedding_dim * 4) / (1024**3)


class PyTorchEmbeddingBagCollection(nn.Module):
    """Pure PyTorch EmbeddingBagCollection with identical input/output contract to TorchRec.

    Accepts either StaticKeyedJaggedTensor or torchrec.KeyedJaggedTensor and returns
    a stacked tensor of shape [batch_size, num_tables, embedding_dim].

    When `use_gather_reduce=True` (default on TPU), uses `nn.Embedding` + `.sum(dim=1)`
    instead of `nn.EmbeddingBag`, bypassing a TorchTPU 0.3.0 OpenXLA e0102 backward
    shape mismatch in `aten._embedding_bag_backward` and unlocking full-graph
    `torch.compile(backend="tpu")`.
    """

    def __init__(
        self,
        table_sizes: List[int],
        embedding_dim: int,
        feature_names: Optional[List[str]] = None,
        pooling_mode: str = "sum",
        use_gather_reduce: bool = False,
    ) -> None:
        super().__init__()
        self.table_sizes = list(table_sizes)
        self.embedding_dim = embedding_dim
        self.feature_names = feature_names or [f"cat_{i}" for i in range(len(table_sizes))]
        self.pooling_mode = pooling_mode
        self.use_gather_reduce = use_gather_reduce
        if use_gather_reduce:
            self.tables = nn.ModuleList(
                [
                    nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
                    for vocab_size in self.table_sizes
                ]
            )
        else:
            self.tables = nn.ModuleList(
                [
                    nn.EmbeddingBag(
                        num_embeddings=vocab_size,
                        embedding_dim=embedding_dim,
                        mode=pooling_mode,
                        sparse=False,
                    )
                    for vocab_size in self.table_sizes
                ]
            )
        self._init_weights()

    def _init_weights(self) -> None:
        for table, vocab_size in zip(self.tables, self.table_sizes):
            bound = (1.0 / max(1, vocab_size)) ** 0.5
            nn.init.uniform_(table.weight, -bound, bound)

    def forward(self, sparse_features: object) -> torch.Tensor:
        if isinstance(sparse_features, StaticKeyedJaggedTensor):
            feat_dict = sparse_features.to_dict_2d()
            if self.use_gather_reduce:
                outputs = []
                for table, name in zip(self.tables, self.feature_names):
                    ids = feat_dict[name]  # [B, L]
                    gathered = table(ids)  # [B, L, D]
                    pooled = gathered.mean(dim=1) if self.pooling_mode == "mean" else gathered.sum(dim=1)
                    outputs.append(pooled)
                return torch.stack(outputs, dim=1)
            outputs = [
                table(feat_dict[name])
                for table, name in zip(self.tables, self.feature_names)
            ]
            return torch.stack(outputs, dim=1)  # [B, num_tables, D]

        # Support native torchrec KeyedJaggedTensor as well
        if hasattr(sparse_features, "to_dict"):
            jagged_dict = sparse_features.to_dict()
            outputs = []
            for table, name in zip(self.tables, self.feature_names):
                jt = jagged_dict[name]
                outputs.append(table(jt.values(), offsets=jt.offsets()[:-1]))
            return torch.stack(outputs, dim=1)

        raise TypeError(f"Unsupported sparse_features type: {type(sparse_features)}")


class _TorchRecAdapter(nn.Module):
    """Wraps a TorchRec EBC or SparseCoreFusedEmbeddingBagCollection to return [B, F, D]."""

    def __init__(self, inner: nn.Module, feature_names: List[str]) -> None:
        super().__init__()
        self.inner = inner
        self.feature_names = feature_names

    def forward(self, sparse_features: object) -> torch.Tensor:
        if isinstance(sparse_features, StaticKeyedJaggedTensor):
            sparse_features = sparse_features.to_torchrec_kjt()
        kt = self.inner(sparse_features)
        # TorchRec KeyedTensor -> [B, F, D]
        if hasattr(kt, "to_dict"):
            d = kt.to_dict()
            return torch.stack([d[name] for name in self.feature_names], dim=1)
        return kt


def _try_build_sparsecore(
    table_sizes: List[int],
    embedding_dim: int,
    feature_names: List[str],
    device: torch.device,
    sc_cfg: SparseCoreConfig,
) -> Optional[nn.Module]:
    """Attempt to construct TorchRec's TPU SparseCoreFusedEmbeddingBagCollection."""
    if device.type != "tpu":
        return None
    try:
        from torchrec.modules.embedding_configs import EmbeddingBagConfig
        from torchrec.experimental.torch_tpu import (
            SparseCoreEmbeddingConfig,
            SparseCoreFusedEmbeddingBagCollection,
        )
    except Exception:
        return None

    ebc_configs = [
        EmbeddingBagConfig(
            name=f"t_{i}",
            embedding_dim=embedding_dim,
            num_embeddings=vocab,
            feature_names=[name],
        )
        for i, (vocab, name) in enumerate(zip(table_sizes, feature_names))
    ]

    # Inspect constructor signatures so we cleanly support evolving TorchRec 1.9+ APIs
    sc_cfg_params = inspect.signature(SparseCoreEmbeddingConfig.__init__).parameters
    sc_configs = []
    for cfg in ebc_configs:
        kwargs: Dict[str, object] = {}
        if "config" in sc_cfg_params:
            kwargs["config"] = cfg
        elif "embedding_bag_config" in sc_cfg_params:
            kwargs["embedding_bag_config"] = cfg
        if "max_ids_per_partition" in sc_cfg_params:
            kwargs["max_ids_per_partition"] = sc_cfg.max_ids_per_partition
        if "max_unique_ids_per_partition" in sc_cfg_params:
            kwargs["max_unique_ids_per_partition"] = sc_cfg.max_unique_ids_per_partition
        sc_configs.append(SparseCoreEmbeddingConfig(**kwargs) if kwargs else SparseCoreEmbeddingConfig(cfg))

    coll_params = inspect.signature(SparseCoreFusedEmbeddingBagCollection.__init__).parameters
    coll_kwargs: Dict[str, object] = {"tables": sc_configs}
    if "device" in coll_params:
        coll_kwargs["device"] = device
    if "optimizer_type" in coll_params:
        coll_kwargs["optimizer_type"] = sc_cfg.fused_optimizer
    if "learning_rate" in coll_params:
        coll_kwargs["learning_rate"] = sc_cfg.sparse_lr

    inner = SparseCoreFusedEmbeddingBagCollection(**coll_kwargs)
    return _TorchRecAdapter(inner, feature_names)


def _try_build_torchrec_ebc(
    table_sizes: List[int],
    embedding_dim: int,
    feature_names: List[str],
    device: torch.device,
) -> Optional[nn.Module]:
    """Attempt to construct a standard TorchRec EmbeddingBagCollection."""
    try:
        from torchrec.modules.embedding_configs import EmbeddingBagConfig
        from torchrec.modules.embedding_modules import EmbeddingBagCollection
    except Exception:
        return None

    ebc_configs = [
        EmbeddingBagConfig(
            name=f"t_{i}",
            embedding_dim=embedding_dim,
            num_embeddings=vocab,
            feature_names=[name],
        )
        for i, (vocab, name) in enumerate(zip(table_sizes, feature_names))
    ]
    inner = EmbeddingBagCollection(tables=ebc_configs, device=device)
    return _TorchRecAdapter(inner, feature_names)


def build_embedding_collection(
    table_sizes: List[int],
    embedding_dim: int,
    backend: str,
    device: torch.device,
    sparsecore_cfg: Optional[SparseCoreConfig] = None,
    feature_names: Optional[List[str]] = None,
) -> Tuple[nn.Module, EmbeddingBackendInfo]:
    """Build the requested embedding collection with graceful fallback & clear metadata."""
    feature_names = feature_names or [f"cat_{i}" for i in range(len(table_sizes))]
    sc_cfg = sparsecore_cfg or SparseCoreConfig()
    total_rows = int(sum(table_sizes))

    if backend in {"auto", "sparsecore"}:
        sc_mod = _try_build_sparsecore(table_sizes, embedding_dim, feature_names, device, sc_cfg)
        if sc_mod is not None:
            return sc_mod, EmbeddingBackendInfo(
                requested_backend=backend,
                active_backend="sparsecore",
                uses_torchrec_kjt=True,
                uses_fused_sparse_optimizer=True,
                num_tables=len(table_sizes),
                total_rows=total_rows,
                embedding_dim=embedding_dim,
            )
        if backend == "sparsecore":
            warnings.warn(
                "Requested 'sparsecore' backend, but torchrec.experimental.torch_tpu or a "
                "TPU device is unavailable in this environment. Falling back to EBC/PyTorch.",
                stacklevel=2,
            )

    if backend in {"auto", "sparsecore", "ebc"}:
        ebc_mod = _try_build_torchrec_ebc(table_sizes, embedding_dim, feature_names, device)
        if ebc_mod is not None:
            return ebc_mod, EmbeddingBackendInfo(
                requested_backend=backend,
                active_backend="ebc",
                uses_torchrec_kjt=True,
                uses_fused_sparse_optimizer=False,
                num_tables=len(table_sizes),
                total_rows=total_rows,
                embedding_dim=embedding_dim,
            )

    use_gather = (device.type == "tpu")
    pt_mod = PyTorchEmbeddingBagCollection(
        table_sizes=table_sizes,
        embedding_dim=embedding_dim,
        feature_names=feature_names,
        use_gather_reduce=use_gather,
    ).to(device)
    return pt_mod, EmbeddingBackendInfo(
        requested_backend=backend,
        active_backend="tpu_gather" if use_gather else "pytorch",
        uses_torchrec_kjt=False,
        uses_fused_sparse_optimizer=False,
        num_tables=len(table_sizes),
        total_rows=total_rows,
        embedding_dim=embedding_dim,
    )
