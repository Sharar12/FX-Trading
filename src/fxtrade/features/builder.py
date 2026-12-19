"""GPU feature engineering for FX OHLC panels.

All operations are causal (feature at bar t uses only bars <= t) and run as
vectorised torch ops on the GPU.  Computation is performed in float64 for
numerical stability and returned as float32.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAIR_FEATURE_NAMES = [
    "ret_1",
    "ret_2",
    "ret_4",
    "ret_8",
    "ret_24",
    "ret_72",
    "vol_12",
    "vol_48",
    "log_vol_ratio",
    "rsi_14",
    "macd_hist",
    "bb_z_20",
    "range_14",
    "body",
    "clv_12",
    "mom_24",
]
# Subset of pair features supplied for the non-target (cross-asset) pairs.
OTHER_PAIR_SUBSET = ["ret_1", "ret_4", "ret_24", "vol_48"]
OTHER_PAIR_INDICES = [PAIR_FEATURE_NAMES.index(n) for n in OTHER_PAIR_SUBSET]

TIME_FEATURE_NAMES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "gap_log"]


# --------------------------------------------------------------------------- #
# Causal rolling / EMA primitives on (T, C) tensors
# --------------------------------------------------------------------------- #
def _rolling_mean(x: torch.Tensor, w: int) -> torch.Tensor:
    """Mean over the trailing window [t-w+1 .. t] (leading rows use replicated start)."""
    T, C = x.shape
    w = min(w, T)
    xp = F.pad(x.transpose(0, 1).unsqueeze(0), (w - 1, 0), mode="replicate")
    return F.avg_pool1d(xp, kernel_size=w, stride=1).squeeze(0).transpose(0, 1)


def _rolling_var(x: torch.Tensor, w: int) -> torch.Tensor:
    m = _rolling_mean(x, w)
    m2 = _rolling_mean(x * x, w)
    return (m2 - m * m).clamp_min(0.0)


def _rolling_std(x: torch.Tensor, w: int) -> torch.Tensor:
    return _rolling_var(x, w).sqrt()


def _ema(x: torch.Tensor, span: int) -> torch.Tensor:
    """Causal EMA approximated by a truncated, normalised exponential kernel."""
    T, C = x.shape
    alpha = 2.0 / (span + 1.0)
    k = min(T, int(span * 4) + 1)
    weights = (1.0 - alpha) ** torch.arange(k, device=x.device, dtype=x.dtype)
    weights = weights / weights.sum()
    xp = F.pad(x.transpose(0, 1).unsqueeze(0), (k - 1, 0), mode="replicate")
    kernel = weights.view(1, 1, -1).expand(C, 1, k)
    return F.conv1d(xp, kernel, groups=C).squeeze(0).transpose(0, 1)


def _lag_diff(x: torch.Tensor, k: int) -> torch.Tensor:
    """x_t - x_{t-k}, zero for the first k rows."""
    out = torch.zeros_like(x)
    if k < x.shape[0]:
        out[k:] = x[k:] - x[:-k]
    return out


def _pair_features(o: torch.Tensor, h: torch.Tensor, l: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Return (T, P, 16) causal features for every pair."""
    logc = torch.log(c)
    rets = {k: _lag_diff(logc, k) for k in (1, 2, 4, 8, 24, 72)}
    r1 = rets[1]

    vol12 = _rolling_std(r1, 12)
    vol48 = _rolling_std(r1, 48)
    log_vol_ratio = torch.log((vol12 + 1e-8) / (vol48 + 1e-8))

    # RSI(14) mapped to [-1, 1]
    delta = torch.zeros_like(c)
    delta[1:] = c[1:] - c[:-1]
    gain = _rolling_mean(delta.clamp_min(0.0), 14)
    loss = _rolling_mean((-delta).clamp_min(0.0), 14)
    rsi = (gain - loss) / (gain + loss + 1e-12)

    # MACD histogram on log prices (scale free, in ~basis-point units)
    macd = _ema(logc, 12) - _ema(logc, 26)
    macd_sig = _ema(macd, 9)
    macd_hist = (macd - macd_sig) * 100.0

    # Bollinger z-score
    sma20 = _rolling_mean(c, 20)
    sd20 = _rolling_std(c, 20).clamp_min(1e-12)
    bb_z = (c - sma20) / sd20

    rng = (h - l) / c
    range14 = _rolling_mean(rng, 14)
    body = (c - o) / c
    clv = ((2.0 * c - h - l) / (h - l + 1e-12)).clamp(-1.0, 1.0)
    clv12 = _rolling_mean(clv, 12)
    mom24 = c / _rolling_mean(c, 24) - 1.0

    return torch.stack(
        [
            rets[1], rets[2], rets[4], rets[8], rets[24], rets[72],
            vol12, vol48, log_vol_ratio, rsi, macd_hist, bb_z,
            range14, body, clv12, mom24,
        ],
        dim=-1,
    )


def _time_features(ts_sec: torch.Tensor) -> torch.Tensor:
    """Calendar features from UTC epoch seconds: (T, 5)."""
    sec = ts_sec.to(torch.float64)
    hour = torch.remainder(sec, 86400.0) / 86400.0 * (2.0 * math.pi)
    dow_float = torch.floor(sec / 86400.0) + 4.0  # 1970-01-01 was a Thursday
    dow = torch.remainder(dow_float, 7.0) / 7.0 * (2.0 * math.pi)
    gap = torch.zeros_like(sec)
    gap[1:] = (sec[1:] - sec[:-1]) / 3600.0
    gap = gap.clamp(0.0, 240.0)
    gap_log = torch.log1p(gap)
    return torch.stack([torch.sin(hour), torch.cos(hour), torch.sin(dow), torch.cos(dow), gap_log], dim=-1)


class FeatureBuilder(nn.Module):
    """Build the full (T, F) feature matrix on the GPU from an OHLC panel."""

    def __init__(self, pairs: list[str], target_pair: str):
        super().__init__()
        self.pairs = list(pairs)
        self.target_pair = target_pair
        self.target_index = self.pairs.index(target_pair)
        self.other_indices = [i for i in range(len(self.pairs)) if i != self.target_index]
        names = [f"{target_pair}_{n}" for n in PAIR_FEATURE_NAMES]
        for i in self.other_indices:
            names += [f"{self.pairs[i]}_{PAIR_FEATURE_NAMES[j]}" for j in OTHER_PAIR_INDICES]
        names += TIME_FEATURE_NAMES
        self.feature_names = names
        self.n_features = len(names)

    def forward(self, ohlc: torch.Tensor, ts_sec: torch.Tensor) -> torch.Tensor:
        """ohlc: (T, P, 4) [open, high, low, close] on GPU, float64; ts_sec: (T,) int64."""
        o = ohlc[..., 0]
        h = ohlc[..., 1]
        l = ohlc[..., 2]
        c = ohlc[..., 3]
        per_pair = _pair_features(o, h, l, c)  # (T, P, 16)
        target = per_pair[:, self.target_index, :]
        others = per_pair[:, self.other_indices, :][:, :, OTHER_PAIR_INDICES].reshape(ohlc.shape[0], -1)
        t = _time_features(ts_sec)
        x = torch.cat([target, others, t], dim=-1)
        if not torch.isfinite(x).all():
            raise FloatingPointError("non-finite features produced")
        return x.to(torch.float32)
