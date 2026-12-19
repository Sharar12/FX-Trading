"""Expert E — volatility and risk feature block (causal, GPU).

Features (r = log return close_t / close_{t-1}):
    rv_12, rv_48, rv_240      : trailing realised volatility of r
    ewma_vol_94               : RiskMetrics EWMA volatility (lambda=0.94), a
                                causal GARCH(1,1)-style proxy
    vol_ratio_12_48           : log(rv_12 / rv_48)          (expansion/contraction)
    vol_expansion_12_240      : log(rv_12 / rv_240)
    vol_of_vol_12_48          : trailing std of rv_12
    atr_pct_14, parkinson_14, garman_klass_14, range_pct_14
    ret_z_1                   : r_t / rv_48                  (standardised shock)
    down_vol_share_48         : share of squared negative returns in rv_48^2

A true GARCH(1,1) MLE baseline (Expert E / Expert F comparison) is scheduled
for Phase 3; `ewma_vol_94` is the causal proxy used inside the neural features.
"""

from __future__ import annotations

import math

import torch

from . import indicators as ind

_EPS = 1e-12


def _ewma_vol(r: torch.Tensor, lam: float = 0.94, max_lag: int = 100) -> torch.Tensor:
    """Causal EWMA volatility sqrt((1-lam) * sum_k lam^k r_{t-k}^2) via FIR on GPU."""
    T = r.shape[0]
    k = max(1, min(T, max_lag))
    w = (1.0 - lam) * lam ** torch.arange(k, device=r.device, dtype=torch.float64)
    w = w / w.sum()
    r2 = (r * r).to(torch.float64).unsqueeze(0).unsqueeze(0)  # (1, 1, T)
    rp = torch.nn.functional.pad(r2, (k - 1, 0), mode="replicate")
    var = torch.nn.functional.conv1d(rp, w.view(1, 1, k)).squeeze(0).squeeze(0)
    return var.clamp_min(0.0).sqrt()


def volatility_features(
    o: torch.Tensor, h: torch.Tensor, l: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, list[str]]:
    o64 = o.to(torch.float64)
    h64 = h.to(torch.float64)
    l64 = l.to(torch.float64)
    c64 = c.to(torch.float64).clamp_min(_EPS)
    logc = torch.log(c64)
    r = torch.zeros_like(logc)
    r[1:] = logc[1:] - logc[:-1]

    rv12 = ind.rolling_std(r, 12).to(torch.float64)
    rv48 = ind.rolling_std(r, 48).to(torch.float64)
    rv240 = ind.rolling_std(r, 240).to(torch.float64)
    ewma = _ewma_vol(r, 0.94)
    vol_ratio = torch.log((rv12 + _EPS) / (rv48 + _EPS))
    vol_expansion = torch.log((rv12 + _EPS) / (rv240 + _EPS))
    vol_of_vol = ind.rolling_std(rv12, 48).to(torch.float64)

    atr14 = ind.atr(h, l, c, 14).to(torch.float64).clamp_min(_EPS)
    atr_pct = atr14 / c64

    hl = torch.log((h64 / l64.clamp_min(_EPS)).clamp_min(_EPS))
    parkinson = (ind.rolling_mean(hl * hl, 14).to(torch.float64) / (4.0 * math.log(2.0))).clamp_min(0.0).sqrt()
    co = torch.log((c64 / o64.clamp_min(_EPS)).clamp_min(_EPS))
    gk_var = 0.5 * hl * hl - (2.0 * math.log(2.0) - 1.0) * co * co
    garman_klass = ind.rolling_mean(gk_var, 14).to(torch.float64).clamp_min(0.0).sqrt()
    range_pct = ind.rolling_mean((h64 - l64) / c64, 14).to(torch.float64)

    ret_z1 = r / (rv48 + _EPS)
    neg = r.clamp_max(0.0)
    neg_share = ind.rolling_mean(neg * neg, 48).to(torch.float64) / (
        ind.rolling_mean(r * r, 48).to(torch.float64) + _EPS
    )

    cols = [
        ("vol_rv_12", rv12),
        ("vol_rv_48", rv48),
        ("vol_rv_240", rv240),
        ("vol_ewma_94", ewma),
        ("vol_ratio_12_48", vol_ratio),
        ("vol_expansion_12_240", vol_expansion),
        ("vol_of_vol_12_48", vol_of_vol),
        ("vol_atr_pct_14", atr_pct),
        ("vol_parkinson_14", parkinson),
        ("vol_garman_klass_14", garman_klass),
        ("vol_range_pct_14", range_pct),
        ("vol_ret_z_1", ret_z1),
        ("vol_neg_share_48", neg_share),
    ]
    names = [n for n, _ in cols]
    X = torch.stack([v for _, v in cols], dim=-1).to(torch.float32)
    return X, names
