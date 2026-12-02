"""Static-shape recommendation batch container compatible with TorchRec KJT and pure PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

try:
    from torchrec.sparse.jagged_tensor import KeyedJaggedTensor as _TorchRecKJT

    HAS_TORCHREC_KJT = True
except Exception:  # pragma: no cover - missing torchrec or mismatched fbgemm_gpu wheel
    _TorchRecKJT = None
    HAS_TORCHREC_KJT = False


@dataclass
class StaticKeyedJaggedTensor:
    """Drop-in static-shape KJT abstraction when TorchRec is not installed.

    Stores concatenated sparse IDs across F features with uniform fixed lengths
    (batch_size * pooling_factor per feature) to guarantee zero XLA/StableHLO
    recompilations on Google Cloud TPU.
    """

    keys: List[str]
    values: torch.Tensor  # 1D int64/int32 tensor of length sum(lengths)
    lengths: torch.Tensor  # 1D int64/int32 tensor of length F * B
    batch_size: int
    pooling_factor: int

    def to(self, device: torch.device, non_blocking: bool = False) -> "StaticKeyedJaggedTensor":
        return StaticKeyedJaggedTensor(
            keys=self.keys,
            values=self.values.to(device, non_blocking=non_blocking),
            lengths=self.lengths.to(device, non_blocking=non_blocking),
            batch_size=self.batch_size,
            pooling_factor=self.pooling_factor,
        )

    def to_dict_2d(self) -> Dict[str, torch.Tensor]:
        """Slice flat values into {feature_name: Tensor[B, pooling_factor]} with zero Python inner loops."""
        reshaped = self.values.view(len(self.keys), self.batch_size, self.pooling_factor)
        return {k: reshaped[i] for i, k in enumerate(self.keys)}

    def to_torchrec_kjt(self):
        """Convert into a native torchrec.KeyedJaggedTensor if TorchRec is installed."""
        if not HAS_TORCHREC_KJT:
            return self
        return _TorchRecKJT.from_lengths_sync(
            keys=self.keys,
            values=self.values,
            lengths=self.lengths,
        )


@dataclass
class RecSysBatch:
    """Single mini-batch of dense features, sparse IDs, and binary CTR labels."""

    dense_features: torch.Tensor  # [B, num_dense] float32
    sparse_features: StaticKeyedJaggedTensor
    labels: torch.Tensor  # [B] float32 in {0.0, 1.0}

    @property
    def batch_size(self) -> int:
        return int(self.dense_features.shape[0])

    def to(
        self,
        device: torch.device,
        non_blocking: bool = False,
        as_torchrec_kjt: bool = False,
    ) -> Tuple[torch.Tensor, object, torch.Tensor]:
        """Move batch tensors to target device, optionally materializing a TorchRec KJT."""
        dense = self.dense_features.to(device, non_blocking=non_blocking)
        labels = self.labels.to(device, non_blocking=non_blocking)
        sparse = self.sparse_features.to(device, non_blocking=non_blocking)
        if as_torchrec_kjt and HAS_TORCHREC_KJT:
            sparse = sparse.to_torchrec_kjt()
        return dense, sparse, labels
