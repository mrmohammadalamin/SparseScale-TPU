"""High-speed Zipfian synthetic DLRM data generator with learnable CTR signal.

Why Zipfian?
  Real-world recommendation traffic follows a power-law (Zipf) distribution where a
  tiny fraction of hot items/users account for a large share of lookups. Uniform
  random IDs mask SparseCore partition imbalance and cache behavior, whereas Zipfian
  IDs faithfully stress TPU SparseCore hot-key skew and sharding strategies.
"""

from __future__ import annotations

from typing import Iterator, List, Optional
import numpy as np
import torch

from .batch import RecSysBatch, StaticKeyedJaggedTensor


class ZipfianBatchIterator:
    """Vectorized, static-shape batch generator for DLRM / DCNv2 benchmarking."""

    def __init__(
        self,
        num_dense_features: int,
        table_sizes: List[int],
        batch_size: int,
        num_steps: int,
        pooling_factor: int = 1,
        zipf_alpha: float = 1.05,
        seed: int = 42,
        feature_names: Optional[List[str]] = None,
        positive_rate: float = 0.25,
    ) -> None:
        self.num_dense_features = num_dense_features
        self.table_sizes = list(table_sizes)
        self.num_sparse = len(table_sizes)
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.pooling_factor = pooling_factor
        self.zipf_alpha = max(1.01, float(zipf_alpha))
        self.seed = seed
        self.feature_names = feature_names or [f"cat_{i}" for i in range(self.num_sparse)]
        self.positive_rate = positive_rate

        # Precompute fixed lengths tensor once (guaranteed static shape across every step)
        self._static_lengths = torch.full(
            (self.num_sparse * self.batch_size,),
            fill_value=self.pooling_factor,
            dtype=torch.int64,
        )

        # Deterministic synthetic teacher weights so models genuinely learn (AUC > 0.75)
        teacher_rng = np.random.default_rng(seed + 99991)
        self._dense_weights = teacher_rng.normal(0.0, 0.35, size=(num_dense_features,)).astype(np.float32)
        self._sparse_hash_weights = teacher_rng.normal(0.0, 0.25, size=(self.num_sparse,)).astype(np.float32)
        self._bias = float(np.log(positive_rate / (1.0 - positive_rate)))

    def _sample_zipf_ids(self, rng: np.random.Generator, vocab_size: int, count: int) -> np.ndarray:
        """Fast bounded Zipfian sampler using inverse-CDF Pareto approximation.

        Avoids numpy.random.zipf overflow for alpha close to 1.0 while faithfully
        producing heavy-tailed power-law ID skew in O(count) vectorized time.
        """
        if vocab_size <= 1:
            return np.zeros(count, dtype=np.int64)
        u = rng.uniform(0.0, 1.0, size=count)
        # Bounded power-law inverse CDF over [1, vocab_size]
        s = self.zipf_alpha - 1.0
        max_term = float(vocab_size) ** (-s)
        raw = (1.0 - u * (1.0 - max_term)) ** (-1.0 / s)
        ids = np.floor(raw).astype(np.int64) - 1
        return np.clip(ids, 0, vocab_size - 1)

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self) -> Iterator[RecSysBatch]:
        rng = np.random.default_rng(self.seed)
        per_table_elems = self.batch_size * self.pooling_factor

        for _ in range(self.num_steps):
            # Log-normal-like dense features after log1p normalization
            dense_np = np.log1p(
                np.abs(rng.normal(0.0, 2.0, size=(self.batch_size, self.num_dense_features)))
            ).astype(np.float32)

            sparse_chunks = [
                self._sample_zipf_ids(rng, vocab_size, per_table_elems)
                for vocab_size in self.table_sizes
            ]
            sparse_2d = np.stack(sparse_chunks, axis=0)  # [F, B * L]

            # Generate a learnable nonlinear target signal from dense + hot sparse buckets
            first_ids = sparse_2d.reshape(self.num_sparse, self.batch_size, self.pooling_factor)[:, :, 0]
            sparse_signal = np.where((first_ids % 7) < 3, 1.0, -1.0).astype(np.float32)
            logits = (
                dense_np @ self._dense_weights
                + (sparse_signal.T @ self._sparse_hash_weights)
                + self._bias
            )
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -15.0, 15.0)))
            labels_np = (rng.uniform(0.0, 1.0, size=self.batch_size) < probs).astype(np.float32)

            kjt = StaticKeyedJaggedTensor(
                keys=self.feature_names,
                values=torch.from_numpy(sparse_2d.reshape(-1)),
                lengths=self._static_lengths.clone(),
                batch_size=self.batch_size,
                pooling_factor=self.pooling_factor,
            )
            yield RecSysBatch(
                dense_features=torch.from_numpy(dense_np),
                sparse_features=kjt,
                labels=torch.from_numpy(labels_np),
            )
