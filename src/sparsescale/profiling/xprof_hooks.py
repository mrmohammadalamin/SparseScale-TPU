"""Programmatic XProf and PyTorch Profiler session wrapper for Google Cloud TPU."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import warnings
import torch


class ProfilerSession:
    """Coordinated XProf (TPU hardware counters) + PyTorch Profiler (host ops) capture.

    Activates only across [warmup_steps + 1, warmup_steps + active_steps] so trace
    files stay compact and exclude cold-start OpenXLA compilation overhead.
    """

    def __init__(
        self,
        enabled: bool,
        trace_dir: str,
        device: torch.device,
        warmup_steps: int = 5,
        active_steps: int = 5,
        use_xprof: bool = True,
        use_pytorch_profiler: bool = True,
    ) -> None:
        self.enabled = enabled
        self.trace_dir = Path(trace_dir)
        self.device = device
        self.warmup_steps = max(0, int(warmup_steps))
        self.active_steps = max(1, int(active_steps))
        self.use_xprof = use_xprof
        self.use_pytorch_profiler = use_pytorch_profiler

        self._pt_prof: Optional[torch.profiler.profile] = None
        self._xprof_active = False
        self._xprof_backend: Optional[str] = None

    def _start_xprof(self) -> None:
        if not self.use_xprof or self.device.type != "tpu":
            return
        trace_str = str(self.trace_dir.resolve())
        # 1. Native TorchTPU profiler API if available
        try:
            import torch_tpu  # type: ignore

            if hasattr(torch_tpu, "profiler") and hasattr(torch_tpu.profiler, "start_trace"):
                torch_tpu.profiler.start_trace(trace_str)
                self._xprof_active = True
                self._xprof_backend = "torch_tpu"
                return
        except Exception:
            pass

        # 2. Fallback to libtpu / xprof / jax.profiler trace capture (same XPlane format)
        try:
            import jax.profiler as jax_prof  # type: ignore

            jax_prof.start_trace(trace_str)
            self._xprof_active = True
            self._xprof_backend = "jax_xprof"
            return
        except Exception:
            pass

        warnings.warn(
            "XProf programmatic trace capture API not found; falling back to PyTorch Profiler.",
            stacklevel=2,
        )

    def _stop_xprof(self) -> None:
        if not self._xprof_active:
            return
        try:
            if self._xprof_backend == "torch_tpu":
                import torch_tpu  # type: ignore

                torch_tpu.profiler.stop_trace()
            elif self._xprof_backend == "jax_xprof":
                import jax.profiler as jax_prof  # type: ignore

                jax_prof.stop_trace()
        except Exception:
            pass
        finally:
            self._xprof_active = False

    def __enter__(self) -> "ProfilerSession":
        if not self.enabled:
            return self
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        if self.use_pytorch_profiler:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.device.type == "cuda" and torch.cuda.is_available():
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            elif self.device.type == "tpu" and hasattr(torch.profiler.ProfilerActivity, "PrivateUse1"):
                activities.append(torch.profiler.ProfilerActivity.PrivateUse1)
            self._pt_prof = torch.profiler.profile(
                activities=activities,
                schedule=torch.profiler.schedule(
                    wait=0,
                    warmup=self.warmup_steps,
                    active=self.active_steps,
                    repeat=1,
                ),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(str(self.trace_dir)),
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
            self._pt_prof.__enter__()
        return self

    def step(self, step_num: int) -> None:
        if not self.enabled:
            return
        if self._pt_prof is not None:
            self._pt_prof.step()

        # Trigger XProf trace window strictly after warmup steps
        if step_num == self.warmup_steps + 1 and not self._xprof_active:
            self._start_xprof()
        elif step_num == self.warmup_steps + self.active_steps and self._xprof_active:
            self._stop_xprof()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self.enabled:
            return
        if self._xprof_active:
            self._stop_xprof()
        if self._pt_prof is not None:
            self._pt_prof.__exit__(exc_type, exc_val, exc_tb)
            self._pt_prof = None
