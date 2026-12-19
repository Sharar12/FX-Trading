"""Expert B — candlestick / price-action feature block (causal, GPU).

All quantities are deterministic functions of past and current OHLC candles:

* candle anatomy: body ratio, upper/lower wick ratios, close location value,
  relative range, doji flag
* classic single/two-candle patterns: hammer, shooting star, bullish/bearish
  engulfing (exact rules below)
* breakout flags vs the prior 20-candle high/low: genuine breakout, false
  breakout (wick beyond the level, close back inside), range position

Rules (rng = high - low):
    body        = close - open
    doji        = |body| / rng < 0.10
    hammer      = lower_wick >= 2*|body| and upper_wick <= 0.30*rng
    shooting    = upper_wick >= 2*|body| and lower_wick <= 0.30*rng
    bull engulf = prev body < 0 and body > 0 and close >= prev open and open <= prev close
    bear engulf = prev body > 0 and body < 0 and close <= prev open and open >= prev close
    prior_high  = rolling max(high, 20) of bars strictly before t
    breakout_up = close > prior_high
    false_brk_up= high > prior_high and close <= prior_high
"""

from __future__ import annotations

import torch

from . import indicators as ind

_EPS = 1e-12


def price_action_features(
    o: torch.Tensor, h: torch.Tensor, l: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, list[str]]:
    T = int(c.shape[0])
    o64 = o.to(torch.float64)
    h64 = h.to(torch.float64)
    l64 = l.to(torch.float64)
    c64 = c.to(torch.float64)

    rng = (h64 - l64).clamp_min(_EPS)
    body = c64 - o64
    upper_wick = h64 - torch.maximum(o64, c64)
    lower_wick = torch.minimum(o64, c64) - l64

    body_ratio = body / rng
    upper_ratio = upper_wick / rng
    lower_ratio = lower_wick / rng
    clv = (2.0 * c64 - h64 - l64) / rng  # close-location value in [-1, 1]
    range_rel = (h64 - l64) / c64.clamp_min(_EPS)

    doji = ((body.abs() / rng) < 0.10).to(torch.float64)
    hammer = ((lower_wick >= 2.0 * body.abs()) & (upper_wick <= 0.30 * rng)).to(torch.float64)
    shooting = ((upper_wick >= 2.0 * body.abs()) & (lower_wick <= 0.30 * rng)).to(torch.float64)

    prev_o = ind.shift(o64, 1)
    prev_c = ind.shift(c64, 1)
    prev_body = prev_c - prev_o
    bull_engulf = ((prev_body < 0) & (body > 0) & (c64 >= prev_o) & (o64 <= prev_c)).to(torch.float64)
    bear_engulf = ((prev_body > 0) & (body < 0) & (c64 <= prev_o) & (o64 >= prev_c)).to(torch.float64)

    prior_high = ind.shift(ind.rolling_max(h64, 20), 1)
    prior_low = ind.shift(ind.rolling_min(l64, 20), 1)
    breakout_up = (c64 > prior_high).to(torch.float64)
    breakout_dn = (c64 < prior_low).to(torch.float64)
    false_brk_up = ((h64 > prior_high) & (c64 <= prior_high)).to(torch.float64)
    false_brk_dn = ((l64 < prior_low) & (c64 >= prior_low)).to(torch.float64)
    range_pos_20 = (c64 - ind.rolling_min(l64, 20)) / (
        ind.rolling_max(h64, 20) - ind.rolling_min(l64, 20) + _EPS
    )

    # Warm-up rows (20-bar swing lookback needs 20 prior bars):
    #   t < 20 has no complete prior 20-bar window -> neutral values.
    warm = min(20, T)
    for f in (breakout_up, breakout_dn, false_brk_up, false_brk_dn):
        f[:warm] = 0.0
    for f in (bull_engulf, bear_engulf):
        if f.numel():
            f[0] = 0.0
    range_pos_20[:warm] = 0.5

    cols = [
        ("pa_body_ratio", body_ratio),
        ("pa_upper_wick_ratio", upper_ratio),
        ("pa_lower_wick_ratio", lower_ratio),
        ("pa_close_location", clv),
        ("pa_range_rel", range_rel),
        ("pa_doji", doji),
        ("pa_hammer", hammer),
        ("pa_shooting_star", shooting),
        ("pa_bullish_engulfing", bull_engulf),
        ("pa_bearish_engulfing", bear_engulf),
        ("pa_breakout_up_20", breakout_up),
        ("pa_breakout_dn_20", breakout_dn),
        ("pa_false_breakout_up_20", false_brk_up),
        ("pa_false_breakout_dn_20", false_brk_dn),
        ("pa_range_pos_20", range_pos_20),
    ]
    names = [n for n, _ in cols]
    X = torch.stack([v for _, v in cols], dim=-1).to(torch.float32)
    return X, names
