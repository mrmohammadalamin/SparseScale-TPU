"""Zero-dependency ranking quality metrics (ROC-AUC, BCE LogLoss, Calibration) and step telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np


def compute_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact O(N log N) Mann-Whitney U ROC-AUC with tie-aware average ranking."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    n_pos = int(np.sum(y_true == 1.0))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_prob, kind="mergesort")
    sorted_scores = y_prob[order]
    sorted_labels = y_true[order]

    # Assign average 1-based ranks for tied predicted probabilities
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1.0]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_bce_logloss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-7) -> float:
    """Binary cross-entropy log loss with probability clipping for stability."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def compute_calibration(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """CTR calibration ratio: mean(predicted CTR) / mean(observed CTR). Ideal = 1.0."""
    obs = float(np.mean(y_true))
    if obs <= 1e-12:
        return 1.0
    return float(np.mean(y_prob) / obs)


@dataclass
class StepMetricsTracker:
    """Tracks warmup vs. steady-state step times, throughput, and input stall telemetry."""

    batch_size: int
    warmup_steps: int = 5
    step_times_ms: List[float] = field(default_factory=list)
    losses: List[float] = field(default_factory=list)

    def record(self, step_time_s: float, loss: float) -> None:
        self.step_times_ms.append(step_time_s * 1000.0)
        self.losses.append(float(loss))

    def summary(self, avg_input_wait_ms: float = 0.0) -> Dict[str, float]:
        if not self.step_times_ms:
            return {}
        arr = np.asarray(self.step_times_ms, dtype=np.float64)
        steady = arr[self.warmup_steps :] if len(arr) > self.warmup_steps else arr
        first_step_ms = float(arr[0])
        median_ms = float(np.median(steady))
        mean_ms = float(np.mean(steady))
        p95_ms = float(np.percentile(steady, 95))
        p99_ms = float(np.percentile(steady, 99))
        samples_per_sec = float((self.batch_size * 1000.0) / max(mean_ms, 1e-6))
        input_stall_pct = float(min(100.0, (avg_input_wait_ms / max(mean_ms, 1e-6)) * 100.0))

        return {
            "total_steps": float(len(arr)),
            "first_step_ms": round(first_step_ms, 3),
            "steady_mean_step_ms": round(mean_ms, 3),
            "steady_median_step_ms": round(median_ms, 3),
            "steady_p95_step_ms": round(p95_ms, 3),
            "steady_p99_step_ms": round(p99_ms, 3),
            "throughput_samples_per_sec": round(samples_per_sec, 2),
            "avg_input_wait_ms": round(avg_input_wait_ms, 3),
            "input_stall_pct": round(input_stall_pct, 2),
            "initial_loss": round(self.losses[0], 5),
            "final_loss": round(self.losses[-1], 5),
        }
