"""Temporal convolutional network with causal dilations (Bai et al., 2018)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, channels)
        self.norm2 = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.pad(x, (self.pad, 0)))
        y = self.drop(F.gelu(self.norm1(y)))
        y = self.conv2(F.pad(y, (self.pad, 0)))
        y = self.norm2(y)
        return self.drop(F.gelu(y + x))


class TCNModel(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 96,
        n_layers: int = 4,
        kernel_size: int = 3,
        dilation_base: int = 2,
        dropout: float = 0.1,
        pooling: str = "last",
        **_: object,
    ):
        super().__init__()
        self.pooling = pooling
        self.inp = nn.Linear(n_features, d_model)
        self.blocks = nn.ModuleList(
            CausalConvBlock(d_model, kernel_size, dilation_base**i, dropout) for i in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x).transpose(1, 2)  # (B, C, W)
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)
        pooled = h[:, -1, :] if self.pooling == "last" else h.mean(dim=1)
        return self.head(self.norm(pooled)).squeeze(-1)
