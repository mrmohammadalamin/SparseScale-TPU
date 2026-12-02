"""Package console entry points."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Optional

from sparsescale.config import load_config
from sparsescale.engine.trainer import DLRMTrainer, save_summary_json
from sparsescale.profiling.report_gen import generate_benchmark_report


def _build_train_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SparseScale-TPU: Train & Profile DLRM/DCNv2 on Cloud TPU")
    p.add_argument("--config", type=str, required=True, help="Path to YAML experiment config")
    p.add_argument("--experiment-name", type=str, default=None, help="Override experiment_name")
    p.add_argument("--device", type=str, default=None, choices=["auto", "tpu", "cuda", "cpu"])
    p.add_argument("--exec-mode", type=str, default=None, choices=["debug", "eager", "defer_and_fuse", "compile"])
    p.add_argument("--precision", type=str, default=None, choices=["fp32", "bf16"])
    p.add_argument("--embedding-backend", type=str, default=None, choices=["auto", "sparsecore", "ebc", "pytorch"])
    p.add_argument("--interaction", type=str, default=None, choices=["dot", "dcnv2"])
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--eval-steps", type=int, default=None)
    p.add_argument("--profile", action="store_true", help="Enable XProf + PyTorch Profiler trace capture")
    p.add_argument("--no-checkpoint", action="store_true", help="Skip saving checkpoint file")
    p.add_argument("--output-json", type=str, default=None, help="Optional path to save benchmark summary JSON")
    return p


def train_main(argv: Optional[List[str]] = None) -> int:
    args = _build_train_parser().parse_args(argv)
    overrides: Dict[str, object] = {}
    if args.experiment_name is not None:
        overrides["experiment_name"] = args.experiment_name
    if args.device is not None:
        overrides["runtime.device"] = args.device
    if args.exec_mode is not None:
        overrides["runtime.exec_mode"] = args.exec_mode
    if args.precision is not None:
        overrides["runtime.precision"] = args.precision
    if args.embedding_backend is not None:
        overrides["model.embedding_backend"] = args.embedding_backend
    if args.interaction is not None:
        overrides["model.interaction_type"] = args.interaction
    if args.batch_size is not None:
        overrides["data.batch_size"] = args.batch_size
    if args.steps is not None:
        overrides["data.num_train_steps"] = args.steps
    if args.eval_steps is not None:
        overrides["data.num_eval_steps"] = args.eval_steps
    if args.profile:
        overrides["profiling.enabled"] = True

    cfg = load_config(args.config, overrides=overrides)
    trainer = DLRMTrainer(cfg)
    summary = trainer.train(save_checkpoint=not args.no_checkpoint, verbose=True)

    print("\n=== Training Summary ===")
    print(json.dumps(summary.to_dict(), indent=2))

    if args.output_json:
        out = save_summary_json(summary, args.output_json)
        print(f"Saved summary JSON -> {out}")
    return 0


def benchmark_main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="SparseScale-TPU: Automated TorchTPU Execution-Mode Benchmark Suite")
    p.add_argument("--config", type=str, required=True, help="Base YAML config")
    p.add_argument("--output-dir", type=str, default="./reports/benchmarks", help="Directory for JSONs, Markdown report, and chart")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["eager", "defer_and_fuse", "compile"],
        choices=["debug", "eager", "defer_and_fuse", "compile"],
        help="TorchTPU execution modes to benchmark",
    )
    p.add_argument("--precision", type=str, default="bf16", choices=["fp32", "bf16"])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    p.add_argument("--steps", type=int, default=None, help="Override training steps per mode")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    p.add_argument("--profile", action="store_true", help="Capture XProf/PyTorch Profiler traces per run")
    args = p.parse_args(argv)

    all_results: List[Dict[str, object]] = []
    for mode in args.modes:
        overrides: Dict[str, object] = {
            "runtime.device": args.device,
            "runtime.exec_mode": mode,
            "runtime.precision": args.precision,
            "profiling.enabled": args.profile,
            "profiling.trace_dir": f"{args.output_dir}/traces/{mode}",
            "experiment_name": f"bench_{mode}_{args.precision}",
        }
        if args.steps is not None:
            overrides["data.num_train_steps"] = args.steps
        if args.batch_size is not None:
            overrides["data.batch_size"] = args.batch_size

        print(f"\n>>> Running benchmark: mode={mode}, precision={args.precision}, device={args.device}")
        cfg = load_config(args.config, overrides=overrides)
        trainer = DLRMTrainer(cfg)
        summary = trainer.train(save_checkpoint=False, verbose=False)
        save_summary_json(summary, f"{args.output_dir}/{cfg.experiment_name}.json")
        all_results.append(summary.to_dict())
        perf = summary.performance
        print(
            f"    Done: median={perf.get('steady_median_step_ms')} ms, "
            f"throughput={perf.get('throughput_samples_per_sec')} samples/s, "
            f"AUC={summary.eval_metrics.get('roc_auc')}"
        )

    report_path, chart_path = generate_benchmark_report(all_results, args.output_dir)
    print(f"\nBenchmark report written to: {report_path}")
    if chart_path:
        print(f"Benchmark chart written to : {chart_path}")
    return 0
