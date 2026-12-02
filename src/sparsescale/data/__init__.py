"""Data loading, static-shape KJT representation, Criteo preprocessing, and async prefetching."""

from .batch import RecSysBatch, StaticKeyedJaggedTensor
from .pipeline import PrefetchDevicePipeline
from .synthetic import ZipfianBatchIterator

__all__ = [
    "RecSysBatch",
    "StaticKeyedJaggedTensor",
    "PrefetchDevicePipeline",
    "ZipfianBatchIterator",
]
