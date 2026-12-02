"""Automated Markdown report and Matplotlib chart generator for SparseScale-TPU benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _diagnose_bottleneck(entry: Dict[str, Any]) -> str:
    perf = entry.get("performance", {})
    stall_pct = float(perf.get("input_stall_pct", 0.0))
    first_ms = float(perf.get("first_step_ms", 0.0))
    steady_ms = float(perf.get("steady_median_step_ms", 1.0))
    backend = entry.get("embedding_backend", "unknown")
    mode = entry.get("exec_mode", "unknown")

    notes: List[str] = []
    if stall_pct > 15.0:
        notes.append(f"Input-bound ({stall_pct:.1f}% host wait): increase prefetch or pre-collate GCS shards.")
    if first_ms > steady_ms * 5.0 and mode == "compile":
        notes.append("High cold-start compile latency: verify persistent XLA compile cache hits.")
    if backend != "sparsecore" and entry.get("device") == "tpu":
        notes.append("SparseCore inactive: switch embedding_backend to 'sparsecore' on v6e/v5p.")
    if mode in {"debug", "eager"}:
        notes.append("Unfused eager dispatch: evaluate defer_and_fuse or torch.compile(backend='tpu').")
    return " ".join(notes) if notes else "Balanced steady-state execution."


def generate_benchmark_report(
    results: List[Dict[str, Any]],
    output_dir: str | Path,
    title: str = "SparseScale-TPU Benchmark & Optimization Report",
) -> Tuple[Path, Optional[Path]]:
    """Generate a Markdown report and optional Matplotlib chart from benchmark JSON dicts."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sorted_results = sorted(
        results,
        key=lambda r: float(r.get("performance", {}).get("throughput_samples_per_sec", 0.0)),
    )
    baseline_sps = (
        float(sorted_results[0].get("performance", {}).get("throughput_samples_per_sec", 1.0))
        if sorted_results
        else 1.0
    )

    lines = [
        f"# {title}",
        "",
        "## Benchmark Matrix Summary",
        "",
        "| Run | Device | Mode | Precision | Embedding Backend | Interaction | Batch | Median Step (ms) | P99 Step (ms) | Throughput (samples/s) | Speedup | Input Stall % | Eval AUC | Eval LogLoss |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        perf = r.get("performance", {})
        ev = r.get("eval_metrics", {})
        sps = float(perf.get("throughput_samples_per_sec", 0.0))
        speedup = sps / max(baseline_sps, 1e-6)
        lines.append(
            f"| {r.get('experiment_name')} "
            f"| {r.get('device')} "
            f"| `{r.get('exec_mode')}` "
            f"| `{r.get('precision')}` "
            f"| `{r.get('embedding_backend')}` "
            f"| `{r.get('interaction_type')}` "
            f"| {r.get('batch_size')} "
            f"| {perf.get('steady_median_step_ms', 0.0):.2f} "
            f"| {perf.get('steady_p99_step_ms', 0.0):.2f} "
            f"| {sps:,.1f} "
            f"| {speedup:.2f}x "
            f"| {perf.get('input_stall_pct', 0.0):.1f}% "
            f"| {ev.get('roc_auc', 0.0):.4f} "
            f"| {ev.get('bce_logloss', 0.0):.4f} |"
        )

    lines.extend(["", "## Automated Bottleneck Diagnostics", ""])
    for r in results:
        lines.append(f"- **{r.get('experiment_name')}** (`{r.get('exec_mode')}` / `{r.get('embedding_backend')}`): {_diagnose_bottleneck(r)}")

    chart_path: Optional[Path] = None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = [
            f"{r.get('exec_mode')}\n({r.get('embedding_backend')}/{r.get('precision')})"
            for r in results
        ]
        throughputs = [float(r.get("performance", {}).get("throughput_samples_per_sec", 0.0)) for r in results]
        medians = [float(r.get("performance", {}).get("steady_median_step_ms", 0.0)) for r in results]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        ax1.bar(labels, throughputs, color="#1a73e8")
        ax1.set_title("Steady-State Throughput (samples/sec)")
        ax1.set_ylabel("Samples / sec (higher is better)")
        ax1.tick_params(axis="x", rotation=18)

        ax2.bar(labels, medians, color="#34a853")
        ax2.set_title("Median Step Latency (ms)")
        ax2.set_ylabel("Milliseconds (lower is better)")
        ax2.tick_params(axis="x", rotation=18)

        plt.tight_layout()
        chart_path = out_dir / "throughput_latency_comparison.png"
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)

        lines.extend(
            [
                "",
                "## Visual Comparison",
                "",
                f"![Throughput and Latency Comparison]({chart_path.name})",
            ]
        )
    except Exception:
        chart_path = None

    report_path = out_dir / "benchmark_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path, chart_path


def load_results_from_dir(directory: str | Path) -> List[Dict[str, Any]]:
    """Load all benchmark *.json files from a directory."""
    results: List[Dict[str, Any]] = []
    for path in sorted(Path(directory).glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "performance" in data:
            results.append(data)
    return results
