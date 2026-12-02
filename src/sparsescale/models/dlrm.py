"""Modular DLRM and DLRM-DCNv2 recommendation architectures optimized for Cloud TPU."""

from __future__ import annotations

from typing import Dict, List, Tuple
import torch
import torch.nn as nn

from sparsescale.config import ExperimentConfig
from .dcnv2 import LowRankCrossNet
from .embeddings import EmbeddingBackendInfo, build_embedding_collection


def _build_mlp(in_dim: int, layer_dims: List[int], final_activation: bool = True) -> nn.Sequential:
    layers: List[nn.Module] = []
    curr = in_dim
    for idx, out_dim in enumerate(layer_dims):
        layers.append(nn.Linear(curr, out_dim))
        is_last = idx == len(layer_dims) - 1
        if not is_last or final_activation:
            layers.append(nn.ReLU(inplace=False))
        curr = out_dim
    return nn.Sequential(*layers)


class DLRM(nn.Module):
    """Deep Learning Recommendation Model with selectable Dot-Product or DCNv2 interaction.

    Hardware split on Google Cloud TPU:
      - `embeddings` -> TPU SparseCore (memory-bandwidth-bound irregular gathers/scatters)
      - `bottom_mlp`, `interaction`, `top_mlp` -> TPU TensorCore (BF16 MXU dense compute)
    """

    def __init__(
        self,
        num_dense_features: int,
        num_sparse_features: int,
        embedding_dim: int,
        embeddings: nn.Module,
        embedding_info: EmbeddingBackendInfo,
        bottom_mlp_dims: List[int],
        top_mlp_dims: List[int],
        interaction_type: str = "dot",
        dcn_num_layers: int = 3,
        dcn_low_rank: int = 256,
    ) -> None:
        super().__init__()
        self.num_dense_features = num_dense_features
        self.num_sparse_features = num_sparse_features
        self.embedding_dim = embedding_dim
        self.interaction_type = interaction_type
        self.embedding_info = embedding_info

        # Sparse branch (SparseCore)
        self.embeddings = embeddings

        # Dense branch (TensorCore)
        self.bottom_mlp = _build_mlp(num_dense_features, bottom_mlp_dims, final_activation=True)

        num_features = num_sparse_features + 1  # dense projection + F sparse embeddings
        if interaction_type == "dot":
            # Precompute upper-triangular indices as non-persistent buffers for static XLA lowering
            triu_i, triu_j = torch.triu_indices(num_features, num_features, offset=1)
            self.register_buffer("triu_i", triu_i, persistent=False)
            self.register_buffer("triu_j", triu_j, persistent=False)
            interaction_out_dim = embedding_dim + (num_features * (num_features - 1)) // 2
            self.cross_net = None
        elif interaction_type == "dcnv2":
            concat_dim = num_features * embedding_dim
            self.cross_net = LowRankCrossNet(
                in_features=concat_dim,
                num_layers=dcn_num_layers,
                low_rank=dcn_low_rank,
            )
            interaction_out_dim = concat_dim
        else:
            raise ValueError(f"Unsupported interaction_type: {interaction_type}")

        # Top MLP outputs raw binary CTR logits (compute BCEWithLogitsLoss in FP32)
        self.top_mlp = _build_mlp(interaction_out_dim, top_mlp_dims, final_activation=False)

    def _interact(self, dense_x: torch.Tensor, sparse_x: torch.Tensor) -> torch.Tensor:
        # dense_x: [B, D], sparse_x: [B, F, D] -> combined: [B, F+1, D]
        combined = torch.cat([dense_x.unsqueeze(1), sparse_x], dim=1)
        if self.interaction_type == "dot":
            # Pairwise dot-product matrix [B, F+1, F+1]
            dots = torch.bmm(combined, combined.transpose(1, 2))
            flat_triu = dots[:, self.triu_i, self.triu_j]
            return torch.cat([dense_x, flat_triu], dim=1)
        flat = combined.reshape(combined.shape[0], -1)
        return self.cross_net(flat)

    def forward(self, dense_features: torch.Tensor, sparse_features: object) -> torch.Tensor:
        # SparseCore lookup and Bottom MLP are independent -> OpenXLA can overlap both!
        sparse_emb = self.embeddings(sparse_features)  # [B, F, D]
        dense_emb = self.bottom_mlp(dense_features)  # [B, D]
        interacted = self._interact(dense_emb, sparse_emb)
        logits = self.top_mlp(interacted).squeeze(-1)  # [B]
        return logits

    def parameter_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Split dense (TensorCore) and sparse (SparseCore) parameters for dual optimizers."""
        sparse_params = list(self.embeddings.parameters())
        sparse_ids = {id(p) for p in sparse_params}
        dense_params = [p for p in self.parameters() if id(p) not in sparse_ids]
        return dense_params, sparse_params

    def architecture_summary(self) -> Dict[str, object]:
        dense_params, sparse_params = self.parameter_groups()
        return {
            "interaction_type": self.interaction_type,
            "embedding_backend": self.embedding_info.active_backend,
            "uses_fused_sparse_optimizer": self.embedding_info.uses_fused_sparse_optimizer,
            "num_tables": self.embedding_info.num_tables,
            "total_embedding_rows": self.embedding_info.total_rows,
            "embedding_dim": self.embedding_dim,
            "embedding_fp32_gb": round(self.embedding_info.estimated_fp32_gb, 4),
            "dense_param_count": sum(p.numel() for p in dense_params),
            "sparse_param_count": sum(p.numel() for p in sparse_params),
        }


def build_dlrm(cfg: ExperimentConfig, device: torch.device) -> DLRM:
    """Factory that instantiates DLRM/DCNv2 with the configured embedding backend."""
    embeddings, emb_info = build_embedding_collection(
        table_sizes=cfg.data.table_sizes,
        embedding_dim=cfg.model.embedding_dim,
        backend=cfg.model.embedding_backend,
        device=device,
        sparsecore_cfg=cfg.model.sparsecore,
    )
    model = DLRM(
        num_dense_features=cfg.data.num_dense_features,
        num_sparse_features=cfg.data.num_sparse_features,
        embedding_dim=cfg.model.embedding_dim,
        embeddings=embeddings,
        embedding_info=emb_info,
        bottom_mlp_dims=cfg.model.bottom_mlp_dims,
        top_mlp_dims=cfg.model.top_mlp_dims,
        interaction_type=cfg.model.interaction_type,
        dcn_num_layers=cfg.model.dcn_num_layers,
        dcn_low_rank=cfg.model.dcn_low_rank,
    )
    # Move dense modules (and embeddings if not already on device)
    model.bottom_mlp.to(device)
    model.top_mlp.to(device)
    if model.cross_net is not None:
        model.cross_net.to(device)
    if hasattr(model, "triu_i"):
        model.triu_i = model.triu_i.to(device)
        model.triu_j = model.triu_j.to(device)
    return model
