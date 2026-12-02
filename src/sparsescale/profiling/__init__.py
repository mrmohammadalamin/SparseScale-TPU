"""XProf + PyTorch Profiler capture utilities and benchmark report generation."""

from .report_gen import generate_benchmark_report
from .xprof_hooks import ProfilerSession

__all__ = ["ProfilerSession", "generate_benchmark_report"]
