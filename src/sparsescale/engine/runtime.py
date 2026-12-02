"""Native TorchTPU runtime detection, execution mode configuration, and compilation control."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import importlib.util
import os
from pathlib import Path
from typing import Any, Dict, Tuple
import warnings
import torch
import torch.nn as nn


@dataclass
class RuntimeEnvironment:
    device: torch.device
    exec_mode: str
    precision: str
    is_tpu: bool
    has_torch_tpu: bool
    has_sparsecore_api: bool
    world_size: int
    rank: int
    compile_cache_dir: str
    tpu_properties: Dict[str, Any] = field(default_factory=dict)


def detect_tpu_capabilities() -> Dict[str, Any]:
    """Inspect whether TorchTPU, TorchRec, and TPU SparseCore hardware/APIs are available."""
    has_torch_tpu = importlib.util.find_spec("torch_tpu") is not None
    has_torchrec = importlib.util.find_spec("torchrec") is not None
    has_sparsecore_api = False

    if has_torchrec:
        try:
            has_sparsecore_api = importlib.util.find_spec("torchrec.experimental.torch_tpu") is not None
        except Exception:
            has_sparsecore_api = False

    tpu_available = False
    tpu_count = 0
    tpu_props: Dict[str, Any] = {}

    if has_torch_tpu:
        try:
            import torch_tpu  # type: ignore  # noqa: F401

            # TorchTPU 0.3+ requires PyTorch's standard torch.accelerator API
            if hasattr(torch, "accelerator") and torch.accelerator.is_available():
                curr = torch.accelerator.current_accelerator()
                if curr is not None and curr.type == "tpu":
                    tpu_available = True
                    tpu_count = int(torch.accelerator.device_count())

            if not tpu_available:
                _probe = torch.zeros(1, device="tpu")
                tpu_available = _probe.device.type == "tpu"
                if tpu_available:
                    tpu_count = 1

            if tpu_available and hasattr(torch, "tpu") and hasattr(torch.tpu, "get_device_properties"):
                props = torch.tpu.get_device_properties()
                tpu_props = {
                    "name": getattr(props, "name", "TPU"),
                    "hbm_gb_per_chip": round(getattr(props, "hbm_bytes_per_chip", 0) / (1024**3), 2),
                    "bf16_tflops_per_chip": round(getattr(props, "bf16_flops_per_chip", 0) / 1e12, 1),
                    "sparse_cores_per_device": int(getattr(props, "sparse_cores_per_device", 0)),
                    "sparse_core_simd_width": int(getattr(props, "sparse_core_simd_width", 0)),
                }
        except Exception:
            tpu_available = False

    cuda_available = torch.cuda.is_available()
    recommended = "tpu" if tpu_available else ("cuda" if cuda_available else "cpu")

    return {
        "torch_version": torch.__version__,
        "has_torch_tpu": has_torch_tpu,
        "tpu_available": tpu_available,
        "tpu_device_count": tpu_count,
        "tpu_properties": tpu_props,
        "has_torchrec": has_torchrec,
        "has_sparsecore_api": has_sparsecore_api,
        "cuda_available": cuda_available,
        "recommended_device": recommended,
    }


def _resolve_device(requested: str, caps: Dict[str, Any]) -> torch.device:
    if requested == "auto":
        return torch.device(caps["recommended_device"])
    if requested == "tpu":
        if caps["tpu_available"]:
            return torch.device("tpu")
        warnings.warn(
            "Requested device='tpu', but no active TorchTPU device was detected. "
            f"Falling back to '{caps['recommended_device']}'.",
            stacklevel=2,
        )
        return torch.device(caps["recommended_device"])
    if requested == "cuda" and not caps["cuda_available"]:
        warnings.warn("Requested device='cuda', but CUDA is unavailable. Falling back to 'cpu'.", stacklevel=2)
        return torch.device("cpu")
    return torch.device(requested)


def _apply_native_tpu_eager_mode(exec_mode: str) -> None:
    """Configure TorchTPU 0.3+ programmatic EagerMode enum when running on TPU."""
    if not (hasattr(torch, "tpu") and hasattr(torch.tpu, "set_eager_mode") and hasattr(torch.tpu, "EagerMode")):
        return
    mode_map = {
        "debug": torch.tpu.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING,
        "eager": torch.tpu.EagerMode.DEFER_NEVER,
        "defer_and_fuse": torch.tpu.EagerMode.DEFER_AND_FUSE,
        "compile": torch.tpu.EagerMode.DEFER_AND_FUSE,
    }
    target_mode = mode_map.get(exec_mode)
    if target_mode is not None:
        torch.tpu.set_eager_mode(target_mode)


def configure_runtime(
    device_pref: str = "auto",
    exec_mode: str = "eager",
    precision: str = "bf16",
    compile_cache_dir: str = "./compile_cache",
) -> RuntimeEnvironment:
    """Configure TorchTPU environment variables and programmatic EagerMode.

    TorchTPU execution mode mapping:
      - debug          -> EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING + TORCH_TPU_LAUNCH_BLOCKING=1
      - eager          -> EagerMode.DEFER_NEVER (strict async line-by-line eager)
      - defer_and_fuse -> EagerMode.DEFER_AND_FUSE + TORCH_TPU_DEFER_AND_FUSE=1
      - compile        -> Full-graph compilation via torch.compile(backend="tpu")
    """
    caps = detect_tpu_capabilities()
    device = _resolve_device(device_pref, caps)

    os.environ.pop("TORCH_TPU_LAUNCH_BLOCKING", None)
    os.environ.pop("TORCH_TPU_DEFER_AND_FUSE", None)

    if exec_mode == "debug":
        os.environ["TORCH_TPU_LAUNCH_BLOCKING"] = "1"
    elif exec_mode == "defer_and_fuse":
        os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

    if device.type == "tpu":
        _apply_native_tpu_eager_mode(exec_mode)

    cache_path = Path(compile_cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XLA_PERSISTENT_CACHE_PATH", str(cache_path.resolve()))
    os.environ.setdefault("TORCH_TPU_COMPILE_CACHE_DIR", str(cache_path.resolve()))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))

    return RuntimeEnvironment(
        device=device,
        exec_mode=exec_mode,
        precision=precision,
        is_tpu=(device.type == "tpu"),
        has_torch_tpu=caps["has_torch_tpu"],
        has_sparsecore_api=caps["has_sparsecore_api"],
        world_size=world_size,
        rank=rank,
        compile_cache_dir=str(cache_path.resolve()),
        tpu_properties=caps.get("tpu_properties", {}),
    )


def maybe_compile_model(
    model: nn.Module,
    env: RuntimeEnvironment,
) -> Tuple[nn.Module, bool]:
    """Compile the model with TorchTPU's OpenXLA backend when exec_mode == 'compile'."""
    if env.exec_mode != "compile":
        return model, False

    if env.is_tpu:
        return torch.compile(model, backend="tpu"), True

    try:
        backend = "inductor" if env.device.type == "cuda" else "aot_eager"
        return torch.compile(model, backend=backend), True
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"torch.compile fallback failed ({exc}); continuing in eager mode.", stacklevel=2)
        return model, False


def autocast_context(device: torch.device, precision: str):
    """Return a mixed-precision autocast context for TensorCore BF16 compute."""
    if precision != "bf16":
        return nullcontext()
    if device.type in {"tpu", "cuda", "cpu"}:
        try:
            return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        except Exception:
            return nullcontext()
    return nullcontext()


def sync_device(device: torch.device) -> None:
    """Block host until all queued accelerator operations complete (for accurate timing)."""
    if device.type == "tpu":
        if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "synchronize"):
            torch.accelerator.synchronize()
        elif hasattr(torch, "tpu") and hasattr(torch.tpu, "synchronize"):
            torch.tpu.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
