"""Per-timeframe causal feature pipeline (Phase 2).

Assembles the four specialist, mathematically-defined feature blocks into one
``(T, F)`` float32 matrix per timeframe on the GPU:

    ohlcv              primary      scale-free candle sequence (returns, geometry, volume)
    technical          optional legacy   RSI / MACD / EMA / SMA / Bollinger / Stoch / ADX / ATR / ROC
    price_action       optional legacy   candlestick anatomy, patterns, breakouts
    market_structure   optional legacy   swings, BOS, CHoCH, liquidity sweeps, regime flags
    volatility         optional legacy   realised vol, EWMA, Parkinson, Garman-Klass, ...

All features at row ``t`` depend only on bars ``<= t`` (strictly causal).  They
are *raw* (un-normalised); normalisation statistics are fitted on the training
period only by the multi-timeframe dataset builder.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import market_structure, ohlcv, price_action, technical, volatility

BLOCKS = {
    "ohlcv": ohlcv.ohlcv_features,
    "technical": technical.technical_features,
    "price_action": price_action.price_action_features,
    "market_structure": market_structure.market_structure_features,
    "volatility": volatility.volatility_features,
}
# Primary input is normalised OHLCV only.  The legacy indicator blocks remain
# available as optional inputs for old experiments, but they are not mandatory.
DEFAULT_BLOCKS = ("ohlcv",)


@dataclass
class FeatureSpec:
    names: list[str]
    blocks: tuple[str, ...]

    @property
    def n_features(self) -> int:
        return len(self.names)

    def index(self, name: str) -> int:
        return self.names.index(name)


def extract_timeframe_features(
    o: torch.Tensor,
    h: torch.Tensor,
    l: torch.Tensor,
    c: torch.Tensor,
    blocks: tuple[str, ...] | list[str] = DEFAULT_BLOCKS,
    v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Compute causal features for one timeframe of one instrument on CUDA.

    Parameters
    ----------
    o, h, l, c:
        1-D float tensors of length ``T`` on a CUDA device.
    blocks:
        Subset/order of feature blocks from :data:`BLOCKS`.

    Returns
    -------
    X : torch.Tensor
        ``(T, F)`` float32 on the same CUDA device, finite (non-finite warm-up
        values, if any, are replaced by 0).
    names : list[str]
        Feature names in column order.
    """
    if o.dim() != 1 or h.shape != o.shape or l.shape != o.shape or c.shape != o.shape:
        raise ValueError("o, h, l, c must be 1-D tensors with identical length")
    if o.device.type != "cuda":
        raise RuntimeError("extract_timeframe_features is GPU-only (CUDA tensors required)")
    if o.numel() == 0:
        raise ValueError("empty price series")
    if not torch.isfinite(o).all() or not torch.isfinite(h).all() or not torch.isfinite(l).all() or not torch.isfinite(c).all():
        raise ValueError("non-finite OHLC input")
    if (o <= 0).any() or (h <= 0).any() or (l <= 0).any() or (c <= 0).any():
        raise ValueError("OHLC prices must be strictly positive")
    if (h < torch.maximum(o, c)).any() or (l > torch.minimum(o, c)).any() or (h < l).any():
        raise ValueError("OHLC ordering violated (high must be >= open/close and low <= open/close)")

    unknown = [b for b in blocks if b not in BLOCKS]
    if unknown:
        raise ValueError(f"unknown feature block(s) {unknown}; expected {sorted(BLOCKS)}")

    xs: list[torch.Tensor] = []
    names: list[str] = []
    for block in blocks:
        if block == "ohlcv":
            xb, nb = ohlcv.ohlcv_features(o, h, l, c, v)
        else:
            xb, nb = BLOCKS[block](o, h, l, c)
        xb = torch.nan_to_num(xb, nan=0.0, posinf=0.0, neginf=0.0)
        xs.append(xb.to(torch.float32))
        names.extend(nb)

    X = torch.cat(xs, dim=-1).contiguous()
    if X.shape[0] != o.numel() or X.shape[1] != len(names):
        raise RuntimeError(f"feature pipeline shape mismatch: {tuple(X.shape)} vs T={o.numel()}")
    if not torch.isfinite(X).all():
        raise RuntimeError("non-finite features produced")
    return X, names
