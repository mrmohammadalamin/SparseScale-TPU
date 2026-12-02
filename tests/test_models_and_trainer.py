"""Tests for DLRM/DCNv2 models, TorchTPU runtime flags, metrics, sharding, trainer, and reports."""

import os
from pathlib import Path
import numpy as np
import torch

from sparsescale.config import load_config
from sparsescale.engine.metrics import compute_bce_logloss, compute_calibration, compute_roc_auc
from sparsescale.engine.runtime import configure_runtime
from sparsescale.engine.sharding import estimate_sharding_plan
from sparsescale.engine.trainer import DLRMTrainer
from sparsescale.profiling.report_gen import generate_benchmark_report

CONFIG_SMALL = Path(__file__).resolve().parents[1] / "configs" / "dlrm_synth_small.yaml"
CONFIG_SCALE = Path(__file__).resolve().parents[1] / "configs" / "dlrm_scale_v6e4.yaml"


def test_metrics_exactness():
    y_true = np.array([0, 0, 1, 1], dtype=np.float32)
    y_perfect = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float32)
    y_tied = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)

    assert abs(compute_roc_auc(y_true, y_perfect) - 1.0) < 1e-9
    assert abs(compute_roc_auc(y_true, y_tied) - 0.5) < 1e-9
    assert compute_bce_logloss(y_true, y_perfect) < 0.25
    assert abs(compute_calibration(y_true, y_perfect) - 1.0) < 1e-6


def test_torchtpu_execution_mode_env_flags(tmp_path: Path):
    configure_runtime(device_pref="cpu", exec_mode="debug", compile_cache_dir=str(tmp_path))
    assert os.environ.get("TORCH_TPU_LAUNCH_BLOCKING") == "1"
    assert "TORCH_TPU_DEFER_AND_FUSE" not in os.environ

    configure_runtime(device_pref="cpu", exec_mode="defer_and_fuse", compile_cache_dir=str(tmp_path))
    assert os.environ.get("TORCH_TPU_DEFER_AND_FUSE") == "1"
    assert "TORCH_TPU_LAUNCH_BLOCKING" not in os.environ

    configure_runtime(device_pref="cpu", exec_mode="eager", compile_cache_dir=str(tmp_path))
    assert "TORCH_TPU_LAUNCH_BLOCKING" not in os.environ
    assert "TORCH_TPU_DEFER_AND_FUSE" not in os.environ


def test_sharding_planner_v6e4_strategies():
    cfg = load_config(CONFIG_SCALE)
    tw = estimate_sharding_plan(cfg.data.table_sizes, cfg.model.embedding_dim, num_chips=4, strategy="table_wise")
    rw = estimate_sharding_plan(cfg.data.table_sizes, cfg.model.embedding_dim, num_chips=4, strategy="row_wise")
    twrw = estimate_sharding_plan(cfg.data.table_sizes, cfg.model.embedding_dim, num_chips=4, strategy="table_row_wise")

    assert rw.load_imbalance_ratio == 1.0
    assert twrw.load_imbalance_ratio <= tw.load_imbalance_ratio + 0.05
    assert twrw.fits_in_hbm is True
    assert len(twrw.per_chip_memory_gb) == 4


def test_dlrm_and_dcnv2_training_and_report_generation(tmp_path: Path):
    results = []
    for interaction in ("dot", "dcnv2"):
        cfg = load_config(
            CONFIG_SMALL,
            overrides={
                "experiment_name": f"test_{interaction}",
                "runtime.device": "cpu",
                "runtime.exec_mode": "eager",
                "runtime.precision": "fp32",
                "model.interaction_type": interaction,
                "model.dcn_num_layers": 2,
                "model.dcn_low_rank": 64,
                "data.batch_size": 64,
                "data.num_train_steps": 12,
                "data.num_eval_steps": 4,
                "training.checkpoint_dir": str(tmp_path / f"ckpt_{interaction}"),
                "profiling.enabled": True,
                "profiling.trace_dir": str(tmp_path / f"traces_{interaction}"),
                "profiling.warmup_steps": 2,
                "profiling.active_steps": 2,
            },
        )
        trainer = DLRMTrainer(cfg)
        summary = trainer.train(save_checkpoint=True, verbose=False)
        assert summary.checkpoint_path is not None and Path(summary.checkpoint_path).exists()
        assert summary.performance["throughput_samples_per_sec"] > 0
        assert 0.0 <= summary.eval_metrics["roc_auc"] <= 1.0
        results.append(summary.to_dict())

    report_md, chart_png = generate_benchmark_report(results, tmp_path / "report")
    assert report_md.exists()
    assert chart_png is not None and chart_png.exists()
    content = report_md.read_text(encoding="utf-8")
    assert "test_dot" in content and "test_dcnv2" in content
