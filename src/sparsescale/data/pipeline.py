"""Asynchronous host-to-device prefetch pipeline to eliminate TPU input stalls."""

from __future__ import annotations

from queue import Queue
from threading import Thread
import time
from typing import Iterable, Iterator, Optional, Tuple
import torch

from .batch import RecSysBatch


class PrefetchDevicePipeline:
    """Background-threaded double-buffered batch prefetcher with stall-time telemetry.

    Overlaps CPU batch generation / Parquet decoding and Host->Device tensor staging
    with TPU TensorCore/SparseCore execution.
    """

    def __init__(
        self,
        source: Iterable[RecSysBatch],
        device: torch.device,
        prefetch_factor: int = 2,
        as_torchrec_kjt: bool = False,
        non_blocking: bool = True,
    ) -> None:
        self.source = source
        self.device = device
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.as_torchrec_kjt = as_torchrec_kjt
        self.non_blocking = non_blocking and device.type in {"cuda", "tpu"}
        self.total_wait_time_s: float = 0.0
        self.batches_served: int = 0

    @property
    def avg_wait_ms(self) -> float:
        if self.batches_served == 0:
            return 0.0
        return (self.total_wait_time_s / self.batches_served) * 1000.0

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, object, torch.Tensor]]:
        sentinel = object()
        q: Queue = Queue(maxsize=self.prefetch_factor)
        error_box: list[Optional[BaseException]] = [None]

        def _producer() -> None:
            try:
                for batch in self.source:
                    staged = batch.to(
                        self.device,
                        non_blocking=self.non_blocking,
                        as_torchrec_kjt=self.as_torchrec_kjt,
                    )
                    q.put(staged)
            except BaseException as exc:  # pragma: no cover
                error_box[0] = exc
            finally:
                q.put(sentinel)

        worker = Thread(target=_producer, daemon=True)
        worker.start()

        try:
            while True:
                t0 = time.perf_counter()
                item = q.get()
                self.total_wait_time_s += time.perf_counter() - t0
                if item is sentinel:
                    break
                self.batches_served += 1
                yield item
        finally:
            worker.join(timeout=5.0)
            if error_box[0] is not None:
                raise error_box[0]
