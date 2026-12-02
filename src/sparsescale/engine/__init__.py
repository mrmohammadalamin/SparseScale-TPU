"""TorchTPU runtime integration, metrics, multi-chip sharding, and DLRM training engine."""

from .metrics import StepMetricsTracker, compute_bce_logloss, compute_calibration, compute_roc_auc
from .runtime import (
    RuntimeEnvironment,
    autocast_context,
    configure_runtime,
    detect_tpu_capabilities,
    maybe_compile_model,
    sync_device,
)
from .sharding import ShardingPlanSummary, apply_sharding_if_distributed, estimate_sharding_plan
from .trainer import DLRMTrainer, TrainingSummary

__all__ = [
    "RuntimeEnvironment",
    "DLRMTrainer",
    "TrainingSummary",
    "ShardingPlanSummary",
    "StepMetricsTracker",
    "autocast_context",
    "apply_sharding_if_distributed",
    "configure_runtime",
    "detect_tpu_capabilities",
    "estimate_sharding_plan",
    "maybe_compile_model",
    "sync_device",
    "compute_roc_auc",
    "compute_bce_logloss",
    "compute_calibration",
]
