"""Triple-barrier TP/SL trade targets, labels and configuration on the GPU.

For every anchor decision bar (entry at that bar's close) a **long** and a
**short** bracket are simulated over the next ``horizon_candles`` own-timeframe
candles using only the forward high/low path:

* long  : TP touched when ``high >= entry * (1 + tp_bps/1e4)``,
          SL touched when ``low  <= entry * (1 - sl_bps/1e4)``
* short : TP touched when ``low  <= entry * (1 - tp_bps/1e4)``,
          SL touched when ``high >= entry * (1 + sl_bps/1e4)``

Outcome classes are ``SL_FIRST=0``, ``TIMEOUT=1``, ``TP_FIRST=2``.  When both
barriers are touched inside the same candle the conservative assumption is
that **SL was hit first** (intrabar order is unknown at this timeframe).  If
neither barrier is touched within the horizon the trade times out at the close
of candle ``asof + horizon``.

The module also produces the realised maximum favourable / adverse excursion
(MFE/MAE in bps) targets used to train the TP/SL level regression heads.
"""

from __future__ import annotations

import torch

TRADE_DIRECTIONS = ("LONG", "SHORT")
LONG, SHORT = 0, 1
SL, TIMEOUT, TP = 0, 1, 2
TRADE_CLASSES = ("SL_FIRST", "TIMEOUT", "TP_FIRST")


def trade_settings(cfg) -> dict:
    """Resolve ``mtf.trade`` settings and validate them (defaults disabled)."""
    t = cfg.mtf.get("trade", {}) or {}
    research = cfg.get("research", {}) or {}
    leg = float(research.get("cost_bps_per_leg", 0.6))
    out = {
        "enabled": bool(t.get("enabled", False)),
        "horizon_candles": int(t.get("horizon_candles", 180)),
        "tp_bps": float(t.get("tp_bps", 4.0)),
        "sl_bps": float(t.get("sl_bps", 4.0)),
        "cost_bps": float(t.get("cost_bps", 2.0 * leg)),
        "outcome_weight": float(t.get("outcome_weight", 1.0)),
        "level_weight": float(t.get("level_weight", 1.0)),
        "level_beta": float(t.get("level_beta", 1.0)),
    }
    if out["enabled"]:
        if out["horizon_candles"] < 1:
            raise ValueError(f"mtf.trade.horizon_candles must be >= 1, got {out['horizon_candles']}")
        if out["tp_bps"] <= 0.0 or out["sl_bps"] <= 0.0:
            raise ValueError(f"mtf.trade.tp_bps and sl_bps must be > 0, got {out['tp_bps']}, {out['sl_bps']}")
        if out["cost_bps"] < 0.0:
            raise ValueError(f"mtf.trade.cost_bps must be >= 0, got {out['cost_bps']}")
        if out["outcome_weight"] < 0.0 or out["level_weight"] < 0.0:
            raise ValueError("mtf.trade loss weights must be >= 0")
        if out["level_beta"] <= 0.0:
            raise ValueError(f"mtf.trade.level_beta must be > 0, got {out['level_beta']}")
    return out


@torch.no_grad()
def triple_barrier_outcomes(
    high: torch.Tensor,
    low: torch.Tensor,
    close: torch.Tensor,
    asof: torch.Tensor,
    *,
    horizon: int = 180,
    tp_bps: float = 4.0,
    sl_bps: float = 4.0,
) -> dict[str, torch.Tensor]:
    """Simulate fixed TP/SL brackets for long and short trades from each anchor.

    Parameters
    ----------
    high, low, close:
        ``(T,)`` raw-price CUDA tensors of the anchor timeframe.
    asof:
        ``(B,)`` long CUDA tensor of completed-bar indices; entry is the close
        of bar ``asof[b]`` and the future path starts at ``asof[b] + 1``.
    horizon:
        Number of forward candles (bars ``asof+1 .. asof+horizon``) to scan.
    tp_bps, sl_bps:
        Barrier distances in basis points (positive magnitudes).

    Returns
    -------
    dict with CUDA tensors:

    ``outcomes`` : ``(B, 2)`` int64, columns ``(LONG, SHORT)``; values in
        ``{SL_FIRST=0, TIMEOUT=1, TP_FIRST=2}``.
    ``valid`` : ``(B,)`` bool, True iff the full forward horizon exists.
    ``returns_bps`` : ``(B, 2)`` float32 gross trade return in bps
        (``+tp_bps`` / ``-sl_bps`` / timeout close-to-close return).
    ``tp_targets_bps`` : ``(B, 2)`` float32 realised favourable excursion
        (LONG: upward MFE, SHORT: downward MFE), the TP-distance target.
    ``sl_targets_bps`` : ``(B, 2)`` float32 realised adverse excursion
        (LONG: downward MAE, SHORT: upward MAE), the SL-distance target.
    """
    H = int(horizon)
    if H < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if float(tp_bps) <= 0.0 or float(sl_bps) <= 0.0:
        raise ValueError("tp_bps and sl_bps must be > 0")
    if high.dim() != 1 or low.shape != high.shape or close.shape != high.shape:
        raise ValueError("high, low and close must be 1-D tensors of identical length")
    if high.device.type != "cuda" or asof.device != high.device or low.device != high.device or close.device != high.device:
        raise RuntimeError("triple_barrier_outcomes is CUDA-only and expects all tensors on the same GPU")
    if high.numel() < 2:
        raise ValueError("not enough bars for triple-barrier labels")

    dev = high.device
    n = int(close.numel())
    B = int(asof.numel())
    asof = asof.to(device=dev, dtype=torch.long)
    valid = (asof + H) < n

    if B == 0:
        z = torch.zeros((0, 2), device=dev, dtype=torch.float32)
        return {
            "outcomes": torch.zeros((0, 2), device=dev, dtype=torch.long),
            "valid": valid,
            "returns_bps": z,
            "tp_targets_bps": z.clone(),
            "sl_targets_bps": z.clone(),
        }

    steps = torch.arange(1, H + 1, device=dev, dtype=torch.long)
    fut = asof[:, None] + steps[None, :]                       # (B, H)
    safe = fut.clamp(0, n - 1)
    hi = high[safe].to(torch.float32)                          # (B, H)
    lo = low[safe].to(torch.float32)
    entry = close[asof.clamp(0, n - 1)].to(torch.float64).clamp_min(1e-12)
    entry32 = entry.to(torch.float32)

    sl_t = torch.tensor(SL, device=dev, dtype=torch.long)
    to_t = torch.tensor(TIMEOUT, device=dev, dtype=torch.long)
    tp_t = torch.tensor(TP, device=dev, dtype=torch.long)

    def _resolve(tp_hit: torch.Tensor, sl_hit: torch.Tensor) -> torch.Tensor:
        any_hit = tp_hit | sl_hit
        has = any_hit.any(dim=1)
        first = any_hit.to(torch.int8).argmax(dim=1)           # 0 when has is False
        sl_first = sl_hit.gather(1, first[:, None]).squeeze(1)  # ties -> SL (conservative)
        return torch.where(has, torch.where(sl_first, sl_t, tp_t), to_t)

    tf = float(tp_bps) / 1e4
    sf = float(sl_bps) / 1e4
    # Long bracket
    tp_long_p = entry32 * (1.0 + tf)
    sl_long_p = entry32 * (1.0 - sf)
    out_long = _resolve(hi >= tp_long_p[:, None], lo <= sl_long_p[:, None])
    # Short bracket
    tp_short_p = entry32 * (1.0 - tf)
    sl_short_p = entry32 * (1.0 + sf)
    out_short = _resolve(lo <= tp_short_p[:, None], hi >= sl_short_p[:, None])

    end_idx = (asof + H).clamp(0, n - 1)
    end_log = torch.log(close[end_idx].to(torch.float64).clamp_min(1e-12))
    timeout_long = ((end_log - torch.log(entry)) * 1e4).to(torch.float32)
    tp_f = torch.tensor(float(tp_bps), device=dev, dtype=torch.float32)
    sl_f = torch.tensor(float(sl_bps), device=dev, dtype=torch.float32)

    def _gross_ret(outcome: torch.Tensor, timeout_ret: torch.Tensor) -> torch.Tensor:
        return torch.where(outcome == TP, tp_f, torch.where(outcome == SL, -sl_f, timeout_ret))

    ret_long = _gross_ret(out_long, timeout_long)
    ret_short = _gross_ret(out_short, -timeout_long)

    hi_max = torch.cummax(hi, dim=1).values[:, -1].to(torch.float64)
    lo_min = torch.cummin(lo, dim=1).values[:, -1].to(torch.float64)
    mfe_up = ((hi_max / entry - 1.0) * 1e4).clamp_min(0.0).to(torch.float32)
    mfe_dn = ((1.0 - lo_min / entry) * 1e4).clamp_min(0.0).to(torch.float32)
    tp_tgt = torch.stack([mfe_up, mfe_dn], dim=1)             # LONG TP=up, SHORT TP=down
    sl_tgt = torch.stack([mfe_dn, mfe_up], dim=1)             # LONG SL=down, SHORT SL=up

    vmask = valid[:, None]
    outcomes = torch.stack([out_long, out_short], dim=1)
    returns = torch.stack([ret_long, ret_short], dim=1)
    returns = torch.where(vmask, returns, torch.zeros_like(returns))
    tp_tgt = torch.where(vmask, tp_tgt, torch.zeros_like(tp_tgt))
    sl_tgt = torch.where(vmask, sl_tgt, torch.zeros_like(sl_tgt))
    return {
        "outcomes": outcomes,
        "valid": valid,
        "returns_bps": returns.contiguous(),
        "tp_targets_bps": tp_tgt.contiguous(),
        "sl_targets_bps": sl_tgt.contiguous(),
    }
