"""Expert A — technical-analysis feature block (causal, GPU).

Features: RSI(7/14/21), MACD(12,26,9) line & histogram on log price, price
relative to EMA(9/21/50/200) and SMA(5/20/50), Bollinger z-score and bandwidth
(20, 2σ), slow Stochastic(14,3), ADX(14) with +DI/-DI, ATR(14) as % of price and
rate of change over 5/10/20 candles.

Inputs are 1-D float tensors (T,) of one pair on the GPU (CUDA in the pipeline).
Returns (X: (T, F) float32, names: list[str]).
"""

from __future__ import annotations

import torch

from . import indicators as ind

_EPS = 1e-12


def technical_features(
    o: torch.Tensor, h: torch.Tensor, l: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, list[str]]:
    T = c.shape[0]
    c64 = c.to(torch.float64)
    logc = torch.log(c64.clamp_min(_EPS))

    rsi_7 = (ind.rsi(c, 7).to(torch.float64) / 100.0) * 2.0 - 1.0
    rsi_14 = (ind.rsi(c, 14).to(torch.float64) / 100.0) * 2.0 - 1.0
    rsi_21 = (ind.rsi(c, 21).to(torch.float64) / 100.0) * 2.0 - 1.0

    macd_line, _, macd_hist = ind.macd(logc, 12, 26, 9)

    def rel_ema(span: int):
        e = ind.ema(c, span).to(torch.float64)
        return c64 / e.clamp_min(_EPS) - 1.0

    def rel_sma(span: int):
        s = ind.rolling_mean(c64, span).to(torch.float64)
        return c64 / s.clamp_min(_EPS) - 1.0

    mid, upper, lower = ind.bollinger(c, 20, 2.0)
    sd20 = ind.rolling_std(c, 20).to(torch.float64)
    bb_z = (c64 - mid.to(torch.float64)) / sd20.clamp_min(_EPS)
    bb_bw = (upper.to(torch.float64) - lower.to(torch.float64)) / mid.to(torch.float64).clamp_min(_EPS)

    k_slow, d_slow = ind.stochastic(h, l, c, 14, 3)
    k_slow = (k_slow.to(torch.float64) / 100.0) * 2.0 - 1.0
    d_slow = (d_slow.to(torch.float64) / 100.0) * 2.0 - 1.0

    adx_v, pdi, mdi = ind.adx(h, l, c, 14)
    atr14 = ind.atr(h, l, c, 14).to(torch.float64)
    atr_pct = atr14 / c64.clamp_min(_EPS)

    roc5 = ind.roc(c, 5).to(torch.float64)
    roc10 = ind.roc(c, 10).to(torch.float64)
    roc20 = ind.roc(c, 20).to(torch.float64)

    cols = [
        ("tech_rsi_7", rsi_7),
        ("tech_rsi_14", rsi_14),
        ("tech_rsi_21", rsi_21),
        ("tech_macd_line", macd_line),
        ("tech_macd_hist", macd_hist),
        ("tech_ema_9_rel", rel_ema(9)),
        ("tech_ema_21_rel", rel_ema(21)),
        ("tech_ema_50_rel", rel_ema(50)),
        ("tech_ema_200_rel", rel_ema(200)),
        ("tech_sma_5_rel", rel_sma(5)),
        ("tech_sma_20_rel", rel_sma(20)),
        ("tech_sma_50_rel", rel_sma(50)),
        ("tech_bb_z_20", bb_z),
        ("tech_bb_bandwidth_20", bb_bw),
        ("tech_stoch_k", k_slow),
        ("tech_stoch_d", d_slow),
        ("tech_adx_14", adx_v.to(torch.float64) / 100.0),
        ("tech_plus_di_14", pdi.to(torch.float64) / 100.0),
        ("tech_minus_di_14", mdi.to(torch.float64) / 100.0),
        ("tech_atr_pct_14", atr_pct),
        ("tech_roc_5", roc5),
        ("tech_roc_10", roc10),
        ("tech_roc_20", roc20),
    ]
    for n, v in cols:
        if v.shape[0] != T:
            raise ValueError(f"{n}: expected T={T} rows, got {tuple(v.shape)}")
    names = [n for n, _ in cols]
    X = torch.stack([v for _, v in cols], dim=-1).to(torch.float32)
    return X, names
