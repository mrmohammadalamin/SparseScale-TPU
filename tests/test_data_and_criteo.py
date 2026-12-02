"""Tests for static-shape KJT, Zipfian generator, Criteo TSV->Parquet pipeline, and async prefetch."""

from pathlib import Path
import numpy as np
import torch

from sparsescale.data.criteo_prep import (
    CriteoParquetBatchIterator,
    preprocess_criteo_tsv_to_parquet,
)
from sparsescale.data.pipeline import PrefetchDevicePipeline
from sparsescale.data.synthetic import ZipfianBatchIterator


def test_zipfian_static_shapes_and_power_law_skew():
    table_sizes = [1000] * 26
    it = ZipfianBatchIterator(
        num_dense_features=13,
        table_sizes=table_sizes,
        batch_size=64,
        num_steps=3,
        pooling_factor=2,
        zipf_alpha=1.2,
        seed=7,
    )
    batches = list(it)
    assert len(batches) == 3
    for b in batches:
        assert b.dense_features.shape == (64, 13)
        assert b.labels.shape == (64,)
        assert b.sparse_features.values.shape == (26 * 64 * 2,)
        assert b.sparse_features.lengths.shape == (26 * 64,)
        assert int(b.sparse_features.values.max().item()) < 1000
        assert int(b.sparse_features.values.min().item()) >= 0

    # Verify Zipfian hot-key skew: bottom 10% of IDs should get > 25% of lookups
    vals = batches[0].sparse_features.values.numpy()
    hot_fraction = np.mean(vals < 100)
    assert hot_fraction > 0.25


def test_criteo_tsv_to_parquet_roundtrip(tmp_path: Path):
    tsv = tmp_path / "sample.tsv"
    table_sizes = [100] * 26
    rows = []
    for r in range(20):
        label = str(r % 2)
        dense = [str(r + i) if (r + i) % 3 != 0 else "" for i in range(13)]
        sparse = [f"{(r * 31 + j):08x}" if j % 5 != 0 else "" for j in range(26)]
        rows.append("\t".join([label] + dense + sparse))
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "parquet"
    shards = preprocess_criteo_tsv_to_parquet(tsv, out_dir, table_sizes=table_sizes, rows_per_shard=10)
    assert len(shards) == 2

    reader = CriteoParquetBatchIterator(
        data_dir=str(out_dir),
        batch_size=8,
        num_steps=2,
        table_sizes=table_sizes,
    )
    batches = list(reader)
    assert len(batches) == 2
    assert batches[0].dense_features.shape == (8, 13)
    assert batches[0].sparse_features.values.shape == (26 * 8,)
    assert torch.isfinite(batches[0].dense_features).all()


def test_prefetch_device_pipeline_serves_all_batches():
    src = ZipfianBatchIterator(
        num_dense_features=13,
        table_sizes=[64] * 26,
        batch_size=32,
        num_steps=4,
    )
    pipe = PrefetchDevicePipeline(src, device=torch.device("cpu"), prefetch_factor=2)
    served = list(pipe)
    assert len(served) == 4
    assert pipe.batches_served == 4
    assert pipe.avg_wait_ms >= 0.0
