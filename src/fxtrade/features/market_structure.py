"""Expert B/H — market structure, trend and rule-based regime feature block (causal, GPU).

Swing levels are prior N-candle extremes computed strictly from bars < t
(`shift(rolling_max(high, N), 1)`), so the current candle can break them but
never defines them.  Continuous features are scaled by ATR(14) so they are
comparable across instruments and timeframes; flags are 0/1.

Definitions:
    HH_N, LL_N     : prior swing high rose / prior swing low fell vs N bars earlier
    BOS up / down  : close beyond the prior N-candle swing high / low
    CHoCH up/down  : BOS in the direction opposite to the prior EMA(20)-EMA(100) trend
    sweep high/low : wick beyond prior swing, close back inside (liquidity sweep)
    trend_strength : (EMA20 - EMA100) / ATR
    trend_slope    : (EMA50_t - EMA50_{t-10}) / ATR
    regime flags   : bull trend  = ADX > 25 and +DI > -DI
                     bear trend  = ADX > 25 and -DI > +DI
                     high vol    = RV(12) > 1.5 * RV(48)
                     range       = not bull and not bear
"""

from __future__ import annotations

import torch

from . import indicators as ind

_EPS = 1e-12


def market_structure_features(
    o: torch.Tensor, h: torch.Tensor, l: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, list[str]]:
    T = int(c.shape[0])
    h64 = h.to(torch.float64)
    l64 = l.to(torch.float64)
    c64 = c.to(torch.float64)
    logc = torch.log(c64.clamp_min(_EPS))
    atr14 = ind.atr(h, l, c, 14).to(torch.float64).clamp_min(_EPS)

    prior_high_20 = ind.shift(ind.rolling_max(h64, 20), 1)
    prior_low_20 = ind.shift(ind.rolling_min(l64, 20), 1)
    prior_high_50 = ind.shift(ind.rolling_max(h64, 50), 1)
    prior_low_50 = ind.shift(ind.rolling_min(l64, 50), 1)

    hh20 = (prior_high_20 > ind.shift(prior_high_20, 20)).to(torch.float64)
    ll20 = (prior_low_20 < ind.shift(prior_low_20, 20)).to(torch.float64)

    ema20 = ind.ema(c, 20).to(torch.float64)
    ema50 = ind.ema(c, 50).to(torch.float64)
    ema100 = ind.ema(c, 100).to(torch.float64)
    trend_sign = torch.sign(ema20 - ema100)

    bos_up = (c64 > prior_high_20).to(torch.float64)
    bos_dn = (c64 < prior_low_20).to(torch.float64)
    chop_up = ((c64 > prior_high_20) & (trend_sign < 0)).to(torch.float64)
    chop_dn = ((c64 < prior_low_20) & (trend_sign > 0)).to(torch.float64)
    sweep_high = ((h64 > prior_high_20) & (c64 <= prior_high_20)).to(torch.float64)
    sweep_low = ((l64 < prior_low_20) & (c64 >= prior_low_20)).to(torch.float64)

    dist_high_20 = (prior_high_20 - c64) / atr14
    dist_low_20 = (c64 - prior_low_20) / atr14
    dist_high_50 = (prior_high_50 - c64) / atr14
    dist_low_50 = (c64 - prior_low_50) / atr14

    lo20 = ind.rolling_min(l64, 20)
    hi20 = ind.rolling_max(h64, 20)
    range_pos_20 = (c64 - lo20) / (hi20 - lo20 + _EPS)

    trend_strength = (ema20 - ema100) / atr14
    trend_slope = (ema50 - ind.shift(ema50, 10)) / atr14
    structure_trend = hh20 - ll20

    adx_v, pdi, mdi = ind.adx(h, l, c, 14)
    adx64 = adx_v.to(torch.float64)
    pdi64 = pdi.to(torch.float64)
    mdi64 = mdi.to(torch.float64)

    r = torch.zeros_like(logc)
    r[1:] = logc[1:] - logc[:-1]
    rv12 = ind.rolling_std(r, 12).to(torch.float64)
    rv48 = ind.rolling_std(r, 48).to(torch.float64)
    high_vol = (rv12 > 1.5 * rv48).to(torch.float64)

    bull = ((adx64 > 25.0) & (pdi64 > mdi64)).to(torch.float64)
    bear = ((adx64 > 25.0) & (mdi64 > pdi64)).to(torch.float64)
    rng = 1.0 - torch.maximum(bull, bear)

    # Warm-up rows: `prior_*_20/50` are zero before 20/50 bars exist.
    #   hh20/ll20 compare two 20-bar prior windows -> valid from t >= 40.
    #   BOS / CHoCH / sweeps / 20-bar distances -> valid from t >= 20.
    #   50-bar distances -> valid from t >= 50.
    for f in (bos_up, bos_dn, chop_up, chop_dn, sweep_high, sweep_low, hh20, ll20):
        f[: min(20, T)] = 0.0
    for f in (hh20, ll20, structure_trend):
        f[: min(40, T)] = 0.0
    for f in (dist_high_20, dist_low_20):
        f[: min(20, T)] = 0.0
    for f in (dist_high_50, dist_low_50):
        f[: min(50, T)] = 0.0
    range_pos_20[: min(20, T)] = 0.5

    cols = [
        ("ms_dist_prior_high_20_atr", dist_high_20),
        ("ms_dist_prior_low_20_atr", dist_low_20),
        ("ms_dist_prior_high_50_atr", dist_high_50),
        ("ms_dist_prior_low_50_atr", dist_low_50),
        ("ms_higher_high_20", hh20),
        ("ms_lower_low_20", ll20),
        ("ms_bos_up", bos_up),
        ("ms_bos_dn", bos_dn),
        ("ms_choch_up", chop_up),
        ("ms_choch_dn", chop_dn),
        ("ms_sweep_high", sweep_high),
        ("ms_sweep_low", sweep_low),
        ("ms_range_pos_20", range_pos_20),
        ("ms_structure_trend", structure_trend),
        ("ms_trend_strength_atr", trend_strength),
        ("ms_trend_slope_atr", trend_slope),
        ("ms_ema20_rel", c64 / ema20.clamp_min(_EPS) - 1.0),
        ("ms_ema100_rel", c64 / ema100.clamp_min(_EPS) - 1.0),
        ("ms_regime_bull", bull),
        ("ms_regime_bear", bear),
        ("ms_regime_range", rng),
        ("ms_regime_high_vol", high_vol),
    ]
    names = [n for n, _ in cols]
    X = torch.stack([v for _, v in cols], dim=-1).to(torch.float32)
    return X, names
