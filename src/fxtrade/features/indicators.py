"""Causal GPU indicator primitives for (T,) or (T, C) float tensors.

Every function is strictly causal: the value at row t depends only on rows
<= t.  Leading rows with insufficient history use replicated warm-up values
(consistent with the project's original `FeatureBuilder`).  Computations run
on the tensor's current device (CUDA in this project) in float64 and the
result is returned in the input dtype (float32 at tensor boundaries).

All public functions accept either a 1-D (T,) tensor or a 2-D (T, C) tensor
and return the same rank.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .builder import _ema

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Shape helpers / moving windows
# --------------------------------------------------------------------------- #
def _prep(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if x.dim() == 1:
        return x.to(torch.float64).unsqueeze(-1), True
    if x.dim() == 2:
        return x.to(torch.float64), False
    raise ValueError(f"expected 1-D or 2-D tensor, got shape {tuple(x.shape)}")


def _out(x: torch.Tensor, was_1d: bool, dtype: torch.dtype) -> torch.Tensor:
    if was_1d:
        x = x.squeeze(-1)
    return x.to(dtype)


def shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """x_{t-k}, zero for the first k rows (k >= 0)."""
    x2, was_1d = _prep(x)
    out = torch.zeros_like(x2)
    if k <= 0:
        out = x2.clone()
    elif k < x2.shape[0]:
        out[k:] = x2[:-k]
    return _out(out, was_1d, x.dtype)


def rolling_mean(x: torch.Tensor, w: int) -> torch.Tensor:
    """Trailing mean over [t-w+1 .. t] (replicate warm-up)."""
    x2, was_1d = _prep(x)
    T = x2.shape[0]
    w = max(1, min(int(w), T))
    xp = F.pad(x2.transpose(0, 1).unsqueeze(0), (w - 1, 0), mode="replicate")
    out = F.avg_pool1d(xp, kernel_size=w, stride=1).squeeze(0).transpose(0, 1)
    return _out(out, was_1d, x.dtype)


def rolling_var(x: torch.Tensor, w: int) -> torch.Tensor:
    x2, was_1d = _prep(x)
    mean = rolling_mean(x2, w).to(torch.float64)
    mean2 = rolling_mean(x2 * x2, w).to(torch.float64)
    out = (mean2 - mean * mean).clamp_min(0.0)
    return _out(out, was_1d, x.dtype)


def rolling_std(x: torch.Tensor, w: int) -> torch.Tensor:
    return rolling_var(x, w).to(x.dtype).clamp_min(0.0).sqrt()


def rolling_max(x: torch.Tensor, w: int) -> torch.Tensor:
    x2, was_1d = _prep(x)
    T = x2.shape[0]
    w = max(1, min(int(w), T))
    xp = F.pad(x2.transpose(0, 1).unsqueeze(0), (w - 1, 0), mode="replicate")
    out = F.max_pool1d(xp, kernel_size=w, stride=1).squeeze(0).transpose(0, 1)
    return _out(out, was_1d, x.dtype)


def rolling_min(x: torch.Tensor, w: int) -> torch.Tensor:
    return -rolling_max(-x, w)


def ema(x: torch.Tensor, span: int) -> torch.Tensor:
    """Causal EMA via a truncated, normalised exponential kernel on GPU."""
    x2, was_1d = _prep(x)
    out = _ema(x2.to(torch.float64), int(span))
    return _out(out, was_1d, x.dtype)


def wilder(x: torch.Tensor, period: int) -> torch.Tensor:
    """Wilder's smoothing (alpha = 1/period) == EMA with span 2*period-1."""
    return ema(x, 2 * int(period) - 1)


# --------------------------------------------------------------------------- #
# Technical indicators
# --------------------------------------------------------------------------- #
def true_range(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor) -> torch.Tensor:
    h, was_1d = _prep(high)
    l, _ = _prep(low)
    c, _ = _prep(close)
    prev_c = torch.cat([c[:1], c[:-1]], dim=0)
    tr = torch.maximum(h - l, torch.maximum((h - prev_c).abs(), (l - prev_c).abs()))
    return _out(tr, was_1d, high.dtype)


def atr(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor, period: int = 14) -> torch.Tensor:
    """Average True Range with Wilder smoothing."""
    tr = true_range(high, low, close)
    return wilder(tr, period)


def rsi(close: torch.Tensor, period: int = 14) -> torch.Tensor:
    """Relative Strength Index in [0, 100] (50 when the window is flat)."""
    c, was_1d = _prep(close)
    delta = torch.zeros_like(c)
    delta[1:] = c[1:] - c[:-1]
    gain = rolling_mean(delta.clamp_min(0.0), period).to(torch.float64)
    loss = rolling_mean((-delta).clamp_min(0.0), period).to(torch.float64)
    denom = gain + loss
    out = torch.where(denom > 0, 100.0 * gain / denom.clamp_min(_EPS), torch.full_like(denom, 50.0))
    return _out(out, was_1d, close.dtype)


def macd(
    close: torch.Tensor, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (macd_line, signal_line, histogram). Use log-prices for scale-free output."""
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def bollinger(
    close: torch.Tensor, period: int = 20, num_std: float = 2.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (middle, upper, lower) bands."""
    mid = rolling_mean(close, period)
    sd = rolling_std(close, period)
    sd = torch.nan_to_num(sd, nan=0.0)
    return mid, mid + num_std * sd, mid - num_std * sd


def stochastic(
    high: torch.Tensor, low: torch.Tensor, close: torch.Tensor, k: int = 14, d: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slow stochastic oscillator (%K smoothed by 3, %D = SMA(d) of %K), in [0, 100]."""
    h, was_1d = _prep(high)
    l, _ = _prep(low)
    c, _ = _prep(close)
    hh = rolling_max(h, k).to(torch.float64)
    ll = rolling_min(l, k).to(torch.float64)
    denom = hh - ll
    raw_k = torch.where(denom > 0, 100.0 * (c - ll) / denom.clamp_min(_EPS), torch.full_like(denom, 50.0))
    slow_k = rolling_mean(raw_k, 3).to(torch.float64)
    slow_d = rolling_mean(slow_k, d).to(torch.float64)
    return _out(slow_k, was_1d, high.dtype), _out(slow_d, was_1d, high.dtype)


def adx(
    high: torch.Tensor, low: torch.Tensor, close: torch.Tensor, period: int = 14
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Average Directional Index with Wilder smoothing.

    Returns (adx, plus_di, minus_di); all in [0, 100].
    """
    h, was_1d = _prep(high)
    l, _ = _prep(low)
    c, _ = _prep(close)
    up = torch.zeros_like(h)
    dn = torch.zeros_like(l)
    up[1:] = h[1:] - h[:-1]
    dn[1:] = l[:-1] - l[1:]
    plus_dm = torch.where((up > dn) & (up > 0), up, torch.zeros_like(up))
    minus_dm = torch.where((dn > up) & (dn > 0), dn, torch.zeros_like(dn))

    tr = true_range(h, l, c).to(torch.float64)
    atr_v = wilder(tr, period).to(torch.float64)
    p_di = 100.0 * wilder(plus_dm, period).to(torch.float64) / atr_v.clamp_min(_EPS)
    m_di = 100.0 * wilder(minus_dm, period).to(torch.float64) / atr_v.clamp_min(_EPS)
    dx = torch.where(
        (p_di + m_di) > 0,
        100.0 * (p_di - m_di).abs() / (p_di + m_di).clamp_min(_EPS),
        torch.zeros_like(p_di),
    )
    adx_v = wilder(dx, period).to(torch.float64)
    dt = high.dtype
    return (
        _out(adx_v, was_1d, dt),
        _out(p_di, was_1d, dt),
        _out(m_di, was_1d, dt),
    )


def roc(close: torch.Tensor, period: int) -> torch.Tensor:
    """Rate of change close_t / close_{t-period} - 1 (0 during warm-up)."""
    c, was_1d = _prep(close)
    prev = shift(c, int(period)).to(torch.float64)
    out = torch.where(prev > 0, c / prev.clamp_min(_EPS) - 1.0, torch.zeros_like(c))
    # rows where shift produced a leading zero are warm-up rows
    if 0 < period < c.shape[0]:
        out[:period] = 0.0
    return _out(out, was_1d, close.dtype)
