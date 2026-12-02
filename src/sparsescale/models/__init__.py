"""Recommendation model architectures and SparseCore/TorchRec embedding abstractions."""

from .dcnv2 import LowRankCrossNet
from .dlrm import DLRM, build_dlrm
from .embeddings import (
    EmbeddingBackendInfo,
    PyTorchEmbeddingBagCollection,
    build_embedding_collection,
)

__all__ = [
    "DLRM",
    "LowRankCrossNet",
    "EmbeddingBackendInfo",
    "PyTorchEmbeddingBagCollection",
    "build_dlrm",
    "build_embedding_collection",
]
