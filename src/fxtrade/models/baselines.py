"""Linear and MLP baselines acting on the most recent bar's feature vector."""

from __future__ import annotations

import torch
import torch.nn as nn


class LogitBaseline(nn.Module):
    """Logistic regression on the last step of the window."""

    def __init__(self, n_features: int, **_: object):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x[:, -1, :]).squeeze(-1)


class MLPBaseline(nn.Module):
    """One-hidden-layer MLP on the last step of the window."""

    def __init__(self, n_features: int, hidden: int = 128, dropout: float = 0.1, **_: object):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, -1, :]).squeeze(-1)
