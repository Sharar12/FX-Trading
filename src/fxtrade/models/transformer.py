"""Encoder-only Transformer classifier for multivariate FX sequences."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, window: int, kind: str = "learned"):
        super().__init__()
        if kind == "learned":
            self.embedding = nn.Embedding(window, d_model)
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        else:
            self.embedding = None
            pe = torch.zeros(window, d_model)
            pos = torch.arange(window, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embedding is not None:
            return x + self.embedding.weight.unsqueeze(0)
        return x + self.pe[:, : x.size(1)]


class TransformerModel(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
        pooling: str = "last",
        positional: str = "learned",
        window: int = 96,
        **_: object,
    ):
        super().__init__()
        self.pooling = pooling
        self.inp = nn.Linear(n_features, d_model)
        self.pos = PositionalEncoding(d_model, window, positional)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_mask = None
        h = self.drop(self.pos(self.inp(x)))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        pooled = h[:, -1, :] if self.pooling == "last" else h.mean(dim=1)
        return self.head(self.norm(pooled)).squeeze(-1)
