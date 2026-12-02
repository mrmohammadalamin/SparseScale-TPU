"""Low-Rank Deep & Cross Network v2 (DCNv2) for balanced TensorCore MXU utilization."""

from __future__ import annotations

import torch
import torch.nn as nn


class LowRankCrossNet(nn.Module):
    """Factorized DCNv2 Cross Network: x_{l+1} = x_0 * (U_l (V_l^T x_l) + b_l) + x_l.

    Increases dense arithmetic intensity on TPU v6e 256x256 MXUs compared to pure
    pairwise dot-product interactions while improving CTR ranking accuracy.
    """

    def __init__(self, in_features: int, num_layers: int = 3, low_rank: int = 256) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_layers = num_layers
        self.low_rank = min(low_rank, in_features)

        self.v_layers = nn.ModuleList(
            [nn.Linear(in_features, self.low_rank, bias=False) for _ in range(num_layers)]
        )
        self.u_layers = nn.ModuleList(
            [nn.Linear(self.low_rank, in_features, bias=True) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(in_features) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for v_proj, u_proj, norm in zip(self.v_layers, self.u_layers, self.norms):
            cross = u_proj(v_proj(x))
            x = norm(x0 * cross + x)
        return x
