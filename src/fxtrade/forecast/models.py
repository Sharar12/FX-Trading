"""Forecasting model zoo (from scratch, PyTorch): (B, W, F) -> (B, H) predicted bps returns."""

from __future__ import annotations

import torch
import torch.nn as nn

from ..models.tcn import CausalConvBlock


class LogitForecast(nn.Module):
    """Linear regression from the latest bar's features to the next H returns."""

    def __init__(self, n_features: int, horizon: int, **_: object):
        super().__init__()
        self.linear = nn.Linear(n_features, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x[:, -1, :])


class MLPForecast(nn.Module):
    """Two-hidden-layer MLP on the latest bar's features -> next H returns."""

    def __init__(self, n_features: int, horizon: int, hidden: int = 128, dropout: float = 0.1, **_: object):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x[:, -1, :])


class RecurrentForecast(nn.Module):
    """LSTM / GRU encoder over the context window -> linear head to H steps."""

    def __init__(
        self,
        n_features: int,
        horizon: int,
        cell: str = "lstm",
        d_model: int = 128,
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
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        out, _ = self.rnn(h)
        pooled = out[:, -1, :] if self.pooling == "last" else out.mean(dim=1)
        return self.head(self.norm(pooled))


class TCNForecast(nn.Module):
    """Dilated causal TCN encoder -> linear head to H steps."""

    def __init__(
        self,
        n_features: int,
        horizon: int,
        d_model: int = 128,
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
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x).transpose(1, 2)  # (B, C, W)
        for block in self.blocks:
            h = block(h)
        h = h.transpose(1, 2)
        pooled = h[:, -1, :] if self.pooling == "last" else h.mean(dim=1)
        return self.head(self.norm(pooled))


class TransformerForecast(nn.Module):
    """Encoder over the observed window + H learned future-step queries decoded by a
    Transformer decoder that cross-attends to the encoded history.

    Input : (B, W, F) context window
    Output: (B, H) predicted log returns (bps) for the next H candles
    """

    def __init__(
        self,
        n_features: int,
        horizon: int,
        window: int = 96,
        d_model: int = 128,
        n_heads: int = 4,
        n_enc_layers: int = 3,
        n_dec_layers: int = 2,
        d_ff: int = 256,
        dropout: float = 0.1,
        **_: object,
    ):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.ctx_pos = nn.Embedding(window, d_model)
        self.step_queries = nn.Embedding(horizon, d_model)
        nn.init.normal_(self.ctx_pos.weight, std=0.02)
        nn.init.normal_(self.step_queries.weight, std=0.02)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, W, _ = x.shape
        pos = torch.arange(W, device=x.device)
        memory = self.encoder(self.drop(self.inp(x) + self.ctx_pos(pos).unsqueeze(0)))
        q = self.step_queries.weight.unsqueeze(0).expand(B, -1, -1)
        dec = self.decoder(self.drop(q), memory)
        return self.head(self.norm(dec)).squeeze(-1)  # (B, H)


_REGISTRY = {
    "logit": LogitForecast,
    "mlp": MLPForecast,
    "lstm": RecurrentForecast,
    "gru": RecurrentForecast,
    "tcn": TCNForecast,
    "transformer": TransformerForecast,
}


def build_forecast_model(cfg, n_features: int, horizon: int):
    name = str(cfg.model.name).lower()
    if name not in _REGISTRY:
        raise ValueError(f"unknown forecast model '{name}'; choose from {sorted(_REGISTRY)}")
    kwargs = cfg.model.to_dict()
    kwargs.pop("name", None)
    kwargs["window"] = int(cfg.data.window)
    if name in ("lstm", "gru"):
        kwargs["cell"] = name
    return _REGISTRY[name](n_features=n_features, horizon=horizon, **kwargs)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
