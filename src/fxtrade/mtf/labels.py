"""Causal forward-return targets and cost-aware direction labels on the GPU.

All functions operate on the anchor decision clock defined in Phase 2:

* ``asof[tf]`` is the index of the latest candle of timeframe ``tf`` that is
  fully completed at the decision timestamp (see ``TimeframeStore``).
* For horizon ``h`` (number of own-timeframe candles after the decision candle)
  the target is the cumulative log return in basis points from the close of
  the as-of candle to the close of candle ``asof + h``::

      r[tf, h] = 1e4 * (log(close[asof + h]) - log(close[asof]))

  Labels only ever look *forward* from the decision bar; features only ever
  look backward, so there is no feature/label leakage.
"""

from __future__ import annotations

import torch

DIRECTION_CLASSES = ("SELL", "HOLD", "BUY")
DIRECTION_CLASSES_BINARY = ("SELL", "BUY")
SELL, HOLD, BUY = 0, 1, 2
BINARY_SELL, BINARY_BUY = 0, 1


def direction_class_names(include_hold: bool = True) -> tuple[str, ...]:
    """Class names for the configured direction task."""
    return DIRECTION_CLASSES if include_hold else DIRECTION_CLASSES_BINARY


def forward_returns_bps(
    close: torch.Tensor,
    asof: torch.Tensor,
    horizons: list[int] | tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward cumulative log returns (bps) for every anchor and horizon.

    Parameters
    ----------
    close:
        ``(T,)`` CUDA tensor of raw positive close prices for one timeframe.
    asof:
        ``(B,)`` long CUDA tensor of completed-bar indices (the decision bar).
    horizons:
        Strictly positive horizon lengths in own-timeframe candles.

    Returns
    -------
    returns:
        ``(B, H)`` float32 CUDA cumulative log returns in basis points.
    valid:
        ``(B, H)`` bool CUDA mask; False when ``asof + h`` falls beyond the end
        of the price series (incomplete future label).
    """
    if close.dim() != 1 or close.numel() == 0:
        raise ValueError("close must be a non-empty 1-D tensor")
    if close.device != asof.device:
        raise RuntimeError("close and asof must be on the same device")
    h_list = [int(h) for h in horizons]
    if not h_list or any(h < 1 for h in h_list):
        raise ValueError(f"horizons must be positive integers, got {horizons!r}")

    dev = close.device
    H = torch.tensor(h_list, dtype=torch.long, device=dev)
    max_h = int(H.max())
    n = int(close.numel())
    steps = torch.arange(1, max_h + 1, device=dev, dtype=torch.long)
    fut_idx = asof[:, None] + steps[None, :]                    # (B, max_h)
    valid_path = fut_idx < n
    safe = fut_idx.clamp(0, n - 1)

    c64 = close.to(torch.float64).clamp_min(1e-12)
    base = torch.log(c64[asof])                                 # (B,)
    fut = torch.log(c64[safe])                                  # (B, max_h)
    path_bps = (fut - base[:, None]) * 1e4
    returns = path_bps[:, H - 1].to(torch.float32)              # (B, H)
    valid = (asof[:, None] + H[None, :]) < n
    # Guard against out-of-range as-of bars in defensive callers.
    valid = valid & valid_path[:, H - 1]
    return returns, valid


def direction_labels(
    returns_bps: torch.Tensor,
    threshold_bps: float,
    *,
    include_hold: bool = True,
) -> torch.Tensor:
    """Map returns (bps) to direction classes.

    ``include_hold=True``: SELL=0 (return < -threshold) / HOLD=1 (inside the
    cost dead zone) / BUY=2 (return > +threshold).

    ``include_hold=False``: binary SELL=0 / BUY=1 by the sign of the forward
    return; there is no HOLD class (threshold is ignored).
    """
    if threshold_bps < 0:
        raise ValueError("threshold_bps must be >= 0")
    thr = float(threshold_bps)
    if not include_hold:
        return torch.where(
            returns_bps > 0.0,
            torch.full_like(returns_bps, BINARY_BUY, dtype=torch.long),
            torch.full_like(returns_bps, BINARY_SELL, dtype=torch.long),
        )
    return torch.where(
        returns_bps > thr,
        torch.full_like(returns_bps, BUY, dtype=torch.long),
        torch.where(
            returns_bps < -thr,
            torch.full_like(returns_bps, SELL, dtype=torch.long),
            torch.full_like(returns_bps, HOLD, dtype=torch.long),
        ),
    )
