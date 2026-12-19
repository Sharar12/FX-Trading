"""Raw normalised OHLCV feature block (data-driven pattern learning).

This block replaces the mandatory technical-indicator feature blocks with
scale-free candle representations.  The network learns recurring price patterns
directly from the candle sequence; no RSI/MACD/Bollinger/Fibonacci rules or
hardcoded strategy signals are supplied.

Every feature at row ``t`` uses only bars ``<= t`` (strictly causal).  The
multi-timeframe store applies train-only z-score normalisation afterwards.
"""

from __future__ import annotations

import torch

OHLCV_FEATURE_NAMES = [
    "oc_log_ret_1",
    "oc_open_rel",
    "oc_high_rel",
    "oc_low_rel",
    "oc_body",
    "oc_upper_wick",
    "oc_lower_wick",
    "oc_close_loc",
    "oc_log_range",
    "oc_log_volume",
    "oc_log_volume_change",
]


def ohlcv_features(
    o: torch.Tensor,
    h: torch.Tensor,
    l: torch.Tensor,
    c: torch.Tensor,
    v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[str]]:
    """Return ``(T, 11)`` causal OHLCV features for one timeframe."""
    c64 = c.to(torch.float64).clamp_min(1e-12)
    o64 = o.to(torch.float64).clamp_min(1e-12)
    h64 = h.to(torch.float64).clamp_min(1e-12)
    l64 = l.to(torch.float64).clamp_min(1e-12)

    logc = torch.log(c64)
    log_ret = torch.zeros_like(logc)
    log_ret[1:] = logc[1:] - logc[:-1]

    rng = h64 - l64
    rng_safe = rng.clamp_min(1e-12)
    body_abs = c64 - o64
    upper = h64 - torch.maximum(o64, c64)
    lower = torch.minimum(o64, c64) - l64

    if v is None:
        vol = torch.zeros_like(c64)
    else:
        vol = v.to(device=c.device, dtype=torch.float64).clamp_min(0.0)
    log_vol = torch.log1p(vol)
    log_vol_change = torch.zeros_like(log_vol)
    log_vol_change[1:] = log_vol[1:] - log_vol[:-1]

    x = torch.stack(
        [
            log_ret,
            torch.log(o64) - logc,
            torch.log(h64) - logc,
            torch.log(l64) - logc,
            body_abs / rng_safe,
            upper / rng_safe,
            lower / rng_safe,
            (c64 - l64) / rng_safe,
            torch.log(rng_safe / c64 + 1e-12),
            log_vol,
            log_vol_change,
        ],
        dim=-1,
    )
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).to(torch.float32), list(OHLCV_FEATURE_NAMES)
