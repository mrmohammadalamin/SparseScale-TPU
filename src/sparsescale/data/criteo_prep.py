"""Criteo Kaggle / 1TB TSV-to-Parquet preprocessing and streaming reader (local & GCS).

Pre-processes raw tab-separated Criteo files ONCE into fixed-schema Parquet shards
so Cloud TPU training never wastes host CPU cycles parsing hex strings or computing
log1p transforms on the fly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, List, Optional
import numpy as np
import torch

from .batch import RecSysBatch, StaticKeyedJaggedTensor

NUM_CRITEO_DENSE = 13
NUM_CRITEO_SPARSE = 26


def preprocess_criteo_tsv_to_parquet(
    input_tsv: str | Path,
    output_dir: str | Path,
    table_sizes: List[int],
    rows_per_shard: int = 500_000,
    max_rows: Optional[int] = None,
) -> List[Path]:
    """Convert raw Criteo TSV (label + 13 int dense + 26 hex categorical) into Parquet shards.

    Dense features: missing -> 0, negative clamped to 0, transformed via log1p(x).
    Sparse features: missing -> 0, hex string parsed to int64 modulo table_sizes[j].
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if len(table_sizes) != NUM_CRITEO_SPARSE:
        raise ValueError(f"Expected {NUM_CRITEO_SPARSE} table_sizes, got {len(table_sizes)}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    written_shards: List[Path] = []
    shard_idx = 0
    total_rows = 0

    labels_buf: List[float] = []
    dense_buf: List[List[float]] = []
    sparse_buf: List[List[int]] = []

    def _flush_shard() -> None:
        nonlocal shard_idx
        if not labels_buf:
            return
        dense_arr = np.asarray(dense_buf, dtype=np.float32)
        sparse_arr = np.asarray(sparse_buf, dtype=np.int64)
        columns = {"label": pa.array(np.asarray(labels_buf, dtype=np.float32))}
        for i in range(NUM_CRITEO_DENSE):
            columns[f"dense_{i}"] = pa.array(dense_arr[:, i])
        for j in range(NUM_CRITEO_SPARSE):
            columns[f"cat_{j}"] = pa.array(sparse_arr[:, j])
        table = pa.table(columns)
        shard_file = out_path / f"part-{shard_idx:05d}.parquet"
        pq.write_table(table, shard_file, compression="snappy")
        written_shards.append(shard_file)
        shard_idx += 1
        labels_buf.clear()
        dense_buf.clear()
        sparse_buf.clear()

    with open(input_tsv, "r", encoding="utf-8") as f:
        for line in f:
            if max_rows is not None and total_rows >= max_rows:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 1 + NUM_CRITEO_DENSE + NUM_CRITEO_SPARSE:
                continue
            labels_buf.append(float(parts[0]) if parts[0] else 0.0)

            dense_row: List[float] = []
            for i in range(NUM_CRITEO_DENSE):
                raw_val = parts[1 + i]
                v = float(raw_val) if raw_val else 0.0
                dense_row.append(float(np.log1p(max(0.0, v))))
            dense_buf.append(dense_row)

            sparse_row: List[int] = []
            for j in range(NUM_CRITEO_SPARSE):
                raw_hex = parts[1 + NUM_CRITEO_DENSE + j]
                bucket = (int(raw_hex, 16) % table_sizes[j]) if raw_hex else 0
                sparse_row.append(bucket)
            sparse_buf.append(sparse_row)

            total_rows += 1
            if len(labels_buf) >= rows_per_shard:
                _flush_shard()

    _flush_shard()
    return written_shards


class CriteoParquetBatchIterator:
    """Streaming static-shape Parquet batch iterator supporting local paths and gs:// buckets."""

    def __init__(
        self,
        data_dir: str,
        batch_size: int,
        num_steps: int,
        num_dense_features: int = NUM_CRITEO_DENSE,
        num_sparse_features: int = NUM_CRITEO_SPARSE,
        table_sizes: Optional[List[int]] = None,
    ) -> None:
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_steps = num_steps
        self.num_dense_features = num_dense_features
        self.num_sparse_features = num_sparse_features
        self.table_sizes = table_sizes
        self.feature_names = [f"cat_{j}" for j in range(num_sparse_features)]
        self._static_lengths = torch.ones(
            (num_sparse_features * batch_size,), dtype=torch.int64
        )

    def _discover_shards(self) -> List[str]:
        if self.data_dir.startswith("gs://"):
            import fsspec

            fs = fsspec.filesystem("gcs")
            files = sorted(fs.glob(f"{self.data_dir.rstrip('/')}/*.parquet"))
            return [f"gs://{p}" if not p.startswith("gs://") else p for p in files]
        return sorted(str(p) for p in Path(self.data_dir).glob("*.parquet"))

    def __len__(self) -> int:
        return self.num_steps

    def __iter__(self) -> Iterator[RecSysBatch]:
        import pyarrow.parquet as pq

        shards = self._discover_shards()
        if not shards:
            raise FileNotFoundError(f"No .parquet shards found in {self.data_dir}")

        dense_cols = [f"dense_{i}" for i in range(self.num_dense_features)]
        sparse_cols = [f"cat_{j}" for j in range(self.num_sparse_features)]
        yielded = 0

        while yielded < self.num_steps:
            for shard in shards:
                pf = pq.ParquetFile(shard)
                for rb in pf.iter_batches(batch_size=self.batch_size):
                    if rb.num_rows < self.batch_size:
                        # Drop partial tail batch to preserve strict static shapes on TPU
                        continue
                    labels = np.array(
                        rb.column("label").to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                        copy=True,
                    )
                    dense = np.stack(
                        [rb.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in dense_cols],
                        axis=1,
                    )
                    sparse_list = []
                    for j, c in enumerate(sparse_cols):
                        col_arr = rb.column(c).to_numpy(zero_copy_only=False).astype(np.int64)
                        if self.table_sizes is not None:
                            col_arr = col_arr % self.table_sizes[j]
                        sparse_list.append(col_arr)
                    sparse_flat = np.concatenate(sparse_list, axis=0)

                    kjt = StaticKeyedJaggedTensor(
                        keys=self.feature_names,
                        values=torch.from_numpy(sparse_flat),
                        lengths=self._static_lengths.clone(),
                        batch_size=self.batch_size,
                        pooling_factor=1,
                    )
                    yield RecSysBatch(
                        dense_features=torch.from_numpy(dense),
                        sparse_features=kjt,
                        labels=torch.from_numpy(labels),
                    )
                    yielded += 1
                    if yielded >= self.num_steps:
                        return
