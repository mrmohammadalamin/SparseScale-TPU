#!/usr/bin/env python3
"""Numerical equivalence verifier: CPU FP32 reference vs. target device (TPU / BF16 / Compiled).

Use this before benchmarking optimizations to guarantee that TorchTPU execution modes,
BF16 autocast, and compilation preserve forward logits, loss, and gradient parity.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sparsescale.config import load_config
from sparsescale.data.synthetic import ZipfianBatchIterator
from sparsescale.engine.runtime import autocast_context, configure_runtime, maybe_compile_model, sync_device
from sparsescale.models.dlrm import build_dlrm


def verify_parity(
    config_path: str,
    target_device: str = "auto",
    exec_mode: str = "debug",
    precision: str = "fp32",
    atol: float = 1e-3,
    rtol: float = 1e-2,
) -> bool:
    cfg = load_config(
        config_path,
        overrides={
            "model.embedding_backend": "pytorch",
            "data.num_train_steps": 1,
        },
    )
    env = configure_runtime(device_pref=target_device, exec_mode=exec_mode, precision=precision)

    torch.manual_seed(cfg.seed)
    cpu_device = torch.device("cpu")
    ref_model = build_dlrm(cfg, cpu_device)
    ref_state = copy.deepcopy(ref_model.state_dict())

    target_model = build_dlrm(cfg, env.device)
    target_model.load_state_dict(ref_state)
    target_model, compiled = maybe_compile_model(target_model, env)

    batch = next(
        iter(
            ZipfianBatchIterator(
                num_dense_features=cfg.data.num_dense_features,
                table_sizes=cfg.data.table_sizes,
                batch_size=min(cfg.data.batch_size, 64),
                num_steps=1,
                pooling_factor=cfg.data.pooling_factor,
                zipf_alpha=cfg.data.zipf_alpha,
                seed=cfg.seed,
            )
        )
    )

    criterion = nn.BCEWithLogitsLoss()

    # CPU FP32 reference forward + backward
    ref_dense, ref_sparse, ref_labels = batch.to(cpu_device)
    ref_logits = ref_model(ref_dense, ref_sparse)
    ref_loss = criterion(ref_logits.float(), ref_labels.float())
    ref_loss.backward()

    # Target device forward + backward
    tgt_dense, tgt_sparse, tgt_labels = batch.to(env.device)
    with autocast_context(env.device, precision):
        tgt_logits = target_model(tgt_dense, tgt_sparse)
    tgt_loss = criterion(tgt_logits.float(), tgt_labels.float())
    tgt_loss.backward()
    sync_device(env.device)

    max_logit_diff = float((ref_logits.detach() - tgt_logits.detach().float().cpu()).abs().max().item())
    loss_diff = abs(float(ref_loss.item()) - float(tgt_loss.detach().cpu().item()))

    # Compare bottom_mlp first-layer gradient parity
    ref_grad = ref_model.bottom_mlp[0].weight.grad.detach()
    base_tgt = target_model._orig_mod if hasattr(target_model, "_orig_mod") else target_model
    tgt_grad = base_tgt.bottom_mlp[0].weight.grad.detach().float().cpu()
    max_grad_diff = float((ref_grad - tgt_grad).abs().max().item())

    # Relax tolerance slightly when intentionally verifying BF16 vs FP32
    eff_atol = max(atol, 5e-2) if precision == "bf16" else atol
    passed = (max_logit_diff <= eff_atol) and (loss_diff <= eff_atol) and (max_grad_diff <= eff_atol * 2.0)

    print("=== SparseScale-TPU Numerical Parity Check ===")
    print(f"  Target Device : {env.device} (exec_mode={exec_mode}, precision={precision}, compiled={compiled})")
    print(f"  Max Logit Diff: {max_logit_diff:.6f} (tol={eff_atol})")
    print(f"  Loss Diff     : {loss_diff:.6f}")
    print(f"  Max Grad Diff : {max_grad_diff:.6f}")
    print(f"  Status        : {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    p = argparse.ArgumentParser(description="Verify CPU FP32 vs Target Device numerical parity")
    p.add_argument("--config", type=str, default="configs/dlrm_synth_small.yaml")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    p.add_argument("--exec-mode", type=str, default="debug", choices=["debug", "eager", "defer_and_fuse", "compile"])
    p.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16"])
    args = p.parse_args()
    ok = verify_parity(args.config, target_device=args.device, exec_mode=args.exec_mode, precision=args.precision)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
