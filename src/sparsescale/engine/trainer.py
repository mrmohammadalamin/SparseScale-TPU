"""End-to-end DLRM / DCNv2 training, evaluation, checkpointing, and profiling engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable, List, Optional
import numpy as np
import torch
import torch.nn as nn

from sparsescale.config import ExperimentConfig
from sparsescale.data.batch import RecSysBatch
from sparsescale.data.criteo_prep import CriteoParquetBatchIterator
from sparsescale.data.pipeline import PrefetchDevicePipeline
from sparsescale.data.synthetic import ZipfianBatchIterator
from sparsescale.engine.metrics import (
    StepMetricsTracker,
    compute_bce_logloss,
    compute_calibration,
    compute_roc_auc,
)
from sparsescale.engine.runtime import (
    RuntimeEnvironment,
    autocast_context,
    configure_runtime,
    maybe_compile_model,
    sync_device,
)
from sparsescale.engine.sharding import apply_sharding_if_distributed, estimate_sharding_plan
from sparsescale.models.dlrm import DLRM, build_dlrm
from sparsescale.profiling.xprof_hooks import ProfilerSession


@dataclass
class TrainingSummary:
    experiment_name: str
    device: str
    exec_mode: str
    precision: str
    compiled: bool
    embedding_backend: str
    interaction_type: str
    batch_size: int
    architecture: Dict[str, Any]
    performance: Dict[str, float]
    eval_metrics: Dict[str, float]
    sharding_plan: Dict[str, Any]
    checkpoint_path: Optional[str] = None
    trace_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_data_iterators(cfg: ExperimentConfig):
    """Create train and eval batch iterators according to ExperimentConfig."""
    if cfg.data.dataset == "synthetic":
        train_iter = ZipfianBatchIterator(
            num_dense_features=cfg.data.num_dense_features,
            table_sizes=cfg.data.table_sizes,
            batch_size=cfg.data.batch_size,
            num_steps=cfg.data.num_train_steps,
            pooling_factor=cfg.data.pooling_factor,
            zipf_alpha=cfg.data.zipf_alpha,
            seed=cfg.seed,
        )
        eval_iter = ZipfianBatchIterator(
            num_dense_features=cfg.data.num_dense_features,
            table_sizes=cfg.data.table_sizes,
            batch_size=cfg.data.batch_size,
            num_steps=cfg.data.num_eval_steps,
            pooling_factor=cfg.data.pooling_factor,
            zipf_alpha=cfg.data.zipf_alpha,
            seed=cfg.seed + 10_000,
        )
        return train_iter, eval_iter

    if cfg.data.dataset == "criteo_parquet":
        if not cfg.data.data_dir:
            raise ValueError("data.data_dir must be set when data.dataset == 'criteo_parquet'")
        train_iter = CriteoParquetBatchIterator(
            data_dir=cfg.data.data_dir,
            batch_size=cfg.data.batch_size,
            num_steps=cfg.data.num_train_steps,
            num_dense_features=cfg.data.num_dense_features,
            num_sparse_features=cfg.data.num_sparse_features,
            table_sizes=cfg.data.table_sizes,
        )
        eval_iter = CriteoParquetBatchIterator(
            data_dir=cfg.data.data_dir,
            batch_size=cfg.data.batch_size,
            num_steps=cfg.data.num_eval_steps,
            num_dense_features=cfg.data.num_dense_features,
            num_sparse_features=cfg.data.num_sparse_features,
            table_sizes=cfg.data.table_sizes,
        )
        return train_iter, eval_iter

    raise ValueError(f"Unsupported dataset type: {cfg.data.dataset}")


class DLRMTrainer:
    """Orchestrates DLRM/DCNv2 training on Google Cloud TPU (TorchTPU + TorchRec) or CPU/GPU."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.env: RuntimeEnvironment = configure_runtime(
            device_pref=cfg.runtime.device,
            exec_mode=cfg.runtime.exec_mode,
            precision=cfg.runtime.precision,
            compile_cache_dir=cfg.runtime.compile_cache_dir,
        )

        self.base_model: DLRM = build_dlrm(cfg, self.env.device)
        sharded = apply_sharding_if_distributed(
            self.base_model,
            device=self.env.device,
            strategy=cfg.runtime.sharding_strategy,
            world_size=self.env.world_size,
        )
        self.model, self.compiled = maybe_compile_model(sharded, self.env)
        self.criterion = nn.BCEWithLogitsLoss()

        self.dense_optimizer, self.sparse_optimizer = self._build_optimizers()

    def _build_optimizers(self):
        dense_params, sparse_params = self.base_model.parameter_groups()
        if self.cfg.training.dense_optimizer == "sgd":
            dense_opt = torch.optim.SGD(
                dense_params,
                lr=self.cfg.training.dense_lr,
                weight_decay=self.cfg.training.weight_decay,
            )
        else:
            dense_opt = torch.optim.AdamW(
                dense_params,
                lr=self.cfg.training.dense_lr,
                weight_decay=self.cfg.training.weight_decay,
            )

        # When SparseCoreFusedEmbeddingBagCollection is active, sparse gradients are
        # updated directly inside the fused SparseCore backward pass.
        if self.base_model.embedding_info.uses_fused_sparse_optimizer or not sparse_params:
            sparse_opt = None
        else:
            sparse_kind = self.cfg.model.sparsecore.fused_optimizer
            sparse_lr = self.cfg.model.sparsecore.sparse_lr
            if sparse_kind == "sgd":
                sparse_opt = torch.optim.SGD(sparse_params, lr=sparse_lr)
            elif sparse_kind == "adam":
                sparse_opt = torch.optim.Adam(sparse_params, lr=sparse_lr)
            else:
                sparse_opt = torch.optim.Adagrad(sparse_params, lr=sparse_lr)
        return dense_opt, sparse_opt

    def _save_checkpoint(self, step: int) -> str:
        ckpt_dir = self.cfg.training.checkpoint_dir
        payload = {
            "step": step,
            "experiment_name": self.cfg.experiment_name,
            "model_state_dict": self.base_model.state_dict(),
            "dense_optimizer": self.dense_optimizer.state_dict(),
        }
        if ckpt_dir.startswith("gs://"):
            import fsspec

            target = f"{ckpt_dir.rstrip('/')}/step_{step}.pt"
            with fsspec.open(target, "wb") as f:
                torch.save(payload, f)
            return target

        out_dir = Path(ckpt_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        target_path = out_dir / f"step_{step}.pt"
        torch.save(payload, target_path)
        return str(target_path)

    @torch.no_grad()
    def evaluate(self, eval_source: Iterable[RecSysBatch]) -> Dict[str, float]:
        self.model.eval()
        pipeline = PrefetchDevicePipeline(
            source=eval_source,
            device=self.env.device,
            prefetch_factor=self.cfg.data.prefetch_factor,
            as_torchrec_kjt=self.base_model.embedding_info.uses_torchrec_kjt,
        )
        all_labels: List[np.ndarray] = []
        all_probs: List[np.ndarray] = []

        for dense, sparse, labels in pipeline:
            with autocast_context(self.env.device, self.env.precision):
                logits = self.model(dense, sparse)
            probs = torch.sigmoid(logits.float()).detach().cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.detach().cpu().numpy())

        self.model.train()
        if not all_labels:
            return {}
        y_true = np.concatenate(all_labels)
        y_prob = np.concatenate(all_probs)
        return {
            "roc_auc": round(compute_roc_auc(y_true, y_prob), 5),
            "bce_logloss": round(compute_bce_logloss(y_true, y_prob), 5),
            "calibration": round(compute_calibration(y_true, y_prob), 5),
            "eval_samples": float(len(y_true)),
        }

    def train(self, save_checkpoint: bool = True, verbose: bool = True) -> TrainingSummary:
        train_source, eval_source = build_data_iterators(self.cfg)
        pipeline = PrefetchDevicePipeline(
            source=train_source,
            device=self.env.device,
            prefetch_factor=self.cfg.data.prefetch_factor,
            as_torchrec_kjt=self.base_model.embedding_info.uses_torchrec_kjt,
        )

        warmup = min(self.cfg.profiling.warmup_steps, max(1, self.cfg.data.num_train_steps // 5))
        tracker = StepMetricsTracker(batch_size=self.cfg.data.batch_size, warmup_steps=warmup)

        profiler = ProfilerSession(
            enabled=self.cfg.profiling.enabled,
            trace_dir=self.cfg.profiling.trace_dir,
            device=self.env.device,
            warmup_steps=self.cfg.profiling.warmup_steps,
            active_steps=self.cfg.profiling.active_steps,
            use_xprof=self.cfg.profiling.use_xprof,
            use_pytorch_profiler=self.cfg.profiling.use_pytorch_profiler,
        )

        self.model.train()
        last_step = 0
        eval_metrics: Dict[str, float] = {}

        with profiler:
            for step, (dense, sparse, labels) in enumerate(pipeline, start=1):
                last_step = step
                t0 = time.perf_counter()

                self.dense_optimizer.zero_grad(set_to_none=True)
                if self.sparse_optimizer is not None:
                    self.sparse_optimizer.zero_grad(set_to_none=True)

                with autocast_context(self.env.device, self.env.precision):
                    logits = self.model(dense, sparse)
                # Always compute BCE loss in FP32 for numerical stability
                loss = self.criterion(logits.float(), labels.float())
                loss.backward()

                if self.cfg.training.grad_clip_norm > 0:
                    dense_params, _ = self.base_model.parameter_groups()
                    torch.nn.utils.clip_grad_norm_(dense_params, self.cfg.training.grad_clip_norm)

                self.dense_optimizer.step()
                if self.sparse_optimizer is not None:
                    self.sparse_optimizer.step()

                sync_device(self.env.device)
                dt = time.perf_counter() - t0
                loss_val = float(loss.detach().cpu().item())
                tracker.record(dt, loss_val)
                profiler.step(step)

                if verbose and (step == 1 or step % self.cfg.training.log_every == 0):
                    sps = self.cfg.data.batch_size / max(dt, 1e-6)
                    print(
                        f"[{self.cfg.experiment_name}] step={step:04d}/{self.cfg.data.num_train_steps} "
                        f"loss={loss_val:.4f} step_ms={dt * 1000:.2f} throughput={sps:,.1f} samples/s"
                    )

                if self.cfg.training.eval_every > 0 and step % self.cfg.training.eval_every == 0:
                    eval_metrics = self.evaluate(eval_source)
                    if verbose and eval_metrics:
                        print(
                            f"  -> eval@step={step}: AUC={eval_metrics['roc_auc']:.4f} "
                            f"LogLoss={eval_metrics['bce_logloss']:.4f} "
                            f"Calib={eval_metrics['calibration']:.4f}"
                        )

        if not eval_metrics:
            eval_metrics = self.evaluate(eval_source)

        ckpt_path = self._save_checkpoint(last_step) if save_checkpoint else None
        sharding = estimate_sharding_plan(
            table_sizes=self.cfg.data.table_sizes,
            embedding_dim=self.cfg.model.embedding_dim,
            num_chips=max(1, self.env.world_size),
            strategy=self.cfg.runtime.sharding_strategy,
        )

        return TrainingSummary(
            experiment_name=self.cfg.experiment_name,
            device=str(self.env.device),
            exec_mode=self.env.exec_mode,
            precision=self.env.precision,
            compiled=self.compiled,
            embedding_backend=self.base_model.embedding_info.active_backend,
            interaction_type=self.base_model.interaction_type,
            batch_size=self.cfg.data.batch_size,
            architecture=self.base_model.architecture_summary(),
            performance=tracker.summary(avg_input_wait_ms=pipeline.avg_wait_ms),
            eval_metrics=eval_metrics,
            sharding_plan={
                "strategy": sharding.strategy,
                "num_chips": sharding.num_chips,
                "total_embedding_gb": sharding.total_embedding_gb,
                "max_chip_memory_gb": sharding.max_chip_memory_gb,
                "load_imbalance_ratio": sharding.load_imbalance_ratio,
                "fits_in_hbm": sharding.fits_in_hbm,
            },
            checkpoint_path=ckpt_path,
            trace_dir=self.cfg.profiling.trace_dir if self.cfg.profiling.enabled else None,
        )


def save_summary_json(summary: TrainingSummary, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary.to_dict(), f, indent=2)
    return path
