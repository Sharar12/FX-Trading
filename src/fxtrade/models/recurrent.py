"""LSTM / GRU sequence classifier."""

from __future__ import annotations

import torch
import torch.nn as nn


class RecurrentModel(nn.Module):
    def __init__(
        self,
        n_features: int,
        cell: str = "lstm",
        d_model: int = 96,
        n_layers: int = 2,
        dropout: float = 0.1,
        pooling: str = "last",
        **_: object,
    ):
        super().__init__()
        self.pooling = pooling
        self.inp = nn.Linear(n_features, d_model)
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        out, _ = self.rnn(h)
        pooled = out[:, -1, :] if self.pooling == "last" else out.mean(dim=1)
        return self.head(self.norm(pooled)).squeeze(-1)
