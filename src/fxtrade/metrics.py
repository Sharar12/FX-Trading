"""GPU-only classification metrics and trading-strategy backtest.

All tensors are expected on CUDA; every reduction runs on the GPU and only the
final scalar values are copied to the host for logging.
"""

from __future__ import annotations

import math

import torch

from .env import assert_cuda

_EPS = 1e-12


def _ranks_gpu(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (1-based) with tie handling, computed on the GPU."""
    x = assert_cuda(x.double(), "scores")
    n = x.numel()
    order = torch.argsort(x, stable=True)
    xs = x[order]
    is_new = torch.ones(n, dtype=torch.bool, device=x.device)
    is_new[1:] = xs[1:] != xs[:-1]
    group_id = is_new.cumsum(0) - 1
    starts = torch.nonzero(is_new, as_tuple=False).squeeze(1)
    ends = torch.cat([starts[1:], torch.tensor([n], device=x.device, dtype=starts.dtype)])
    avg_rank = (starts.to(torch.float64) + ends.to(torch.float64) + 1.0) / 2.0
    ranks_sorted = avg_rank[group_id]
    ranks = torch.empty(n, dtype=torch.float64, device=x.device)
    ranks[order] = ranks_sorted
    return ranks


def roc_auc_gpu(y_true: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Mann-Whitney U ROC AUC on GPU (ties handled with average ranks)."""
    y = assert_cuda(y_true, "y").bool()
    s = assert_cuda(scores, "scores")
    n_pos = int(y.sum().item())
    n_neg = int(y.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return torch.tensor(float("nan"), device=s.device)
    ranks = _ranks_gpu(s.float())
    rank_sum_pos = ranks[y].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auc


def classification_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Binary classification metrics from raw logits (GPU)."""
    logits = assert_cuda(logits.float(), "logits")
    y = assert_cuda(y.float(), "y")
    p = torch.sigmoid(logits.double())
    yd = y.double()
    pred = (p >= 0.5).double()

    tp = (pred * yd).sum()
    tn = ((1 - pred) * (1 - yd)).sum()
    fp = (pred * (1 - yd)).sum()
    fn = ((1 - pred) * yd).sum()
    n = yd.sum() * 0 + float(y.numel())

    acc = (tp + tn) / n
    tpr = tp / (tp + fn).clamp_min(1.0)
    tnr = tn / (tn + fp).clamp_min(1.0)
    bacc = 0.5 * (tpr + tnr)
    precision = tp / (tp + fp).clamp_min(1.0)
    recall = tpr
    f1 = 2 * precision * recall / (precision + recall).clamp_min(_EPS)
    brier = ((p - yd) ** 2).mean()
    logloss = -(
        yd * torch.log(p.clamp(1e-7, 1 - 1e-7)) + (1 - yd) * torch.log((1 - p).clamp(1e-7, 1 - 1e-7))
    ).mean()
    auc = roc_auc_gpu(yd, p)
    mean_p = p.mean()
    # Pearson correlation between predicted probability and realised return sign
    ic = torch.corrcoef(torch.stack([p, yd]))[0, 1] if y.numel() > 2 else torch.tensor(float("nan"), device=p.device)

    def f(v: torch.Tensor) -> float:
        return float(v.detach().double().cpu().item())

    return {
        "n": int(y.numel()),
        "accuracy": f(acc),
        "balanced_accuracy": f(bacc),
        "precision": f(precision),
        "recall": f(recall),
        "f1": f(f1),
        "brier": f(brier),
        "logloss": f(logloss),
        "auc": f(auc),
        "mean_p_up": f(mean_p),
        "pos_rate": f(yd.mean()),
        "corr_p_y": f(ic),
    }


def backtest(
    p_up: torch.Tensor,
    fwd_ret: torch.Tensor,
    threshold: float,
    cost_bps: float,
    bars_per_year: float,
    risk_free: float = 0.0,
) -> dict[str, float]:
    """Threshold long/short strategy on predicted P(up), net of proportional costs.

    Signal at bar t: long if p > 0.5 + threshold, short if p < 0.5 - threshold, else flat.
    PnL at bar t: position_t * fwd_ret_t - |position_t - position_{t-1}| * cost_bps/1e4.
    """
    p = assert_cuda(p_up.float(), "p_up").double()
    r = assert_cuda(fwd_ret.float(), "fwd_ret").double()
    device = p.device
    pos = torch.where(p > 0.5 + threshold, 1.0, torch.where(p < 0.5 - threshold, -1.0, 0.0))
    prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=device), pos[:-1]])
    turnover = (pos - prev).abs()
    cost = turnover * (cost_bps / 1e4)
    gross = pos * r
    net = gross - cost

    n = net.numel()
    eq = torch.cat([torch.ones(1, dtype=torch.float64, device=device), torch.cumprod(1.0 + net, 0)])
    total_return = eq[-1] - 1.0
    drawdown = eq / torch.cummax(eq, dim=0).values - 1.0
    max_dd = drawdown.min()

    mean_net = net.mean()
    std_net = net.std(unbiased=True) if n > 1 else torch.tensor(float("nan"), device=device)
    rf_bar = risk_free / bars_per_year if bars_per_year > 0 else 0.0
    excess = net - rf_bar
    sharpe = (
        excess.mean() / excess.std(unbiased=True).clamp_min(_EPS) * math.sqrt(bars_per_year)
        if n > 1 and bars_per_year > 0
        else torch.tensor(float("nan"), device=device)
    )
    ann_return = (
        (1.0 + total_return).clamp_min(_EPS) ** (bars_per_year / n) - 1.0
        if n > 0 and bars_per_year > 0
        else torch.tensor(float("nan"), device=device)
    )
    ann_vol = std_net * math.sqrt(bars_per_year) if n > 1 else torch.tensor(float("nan"), device=device)
    t_stat = mean_net / (std_net / math.sqrt(n)) if n > 1 else torch.tensor(float("nan"), device=device)
    calmar = ann_return / max_dd.abs().clamp_min(_EPS) if n > 0 else torch.tensor(float("nan"), device=device)

    active = pos != 0
    hit_rate = (
        ((pos[active] * r[active]) > 0).double().mean()
        if bool(active.any())
        else torch.tensor(float("nan"), device=device)
    )
    avg_abs_pos = pos.abs().mean() if n > 0 else torch.tensor(0.0, device=device)
    n_trades = (turnover > 0).sum().to(torch.float64) if n > 0 else torch.tensor(0.0, device=device)
    gross_sharpe = (
        gross.mean() / gross.std(unbiased=True).clamp_min(_EPS) * math.sqrt(bars_per_year)
        if n > 1
        else torch.tensor(float("nan"), device=device)
    )

    def f(v: torch.Tensor) -> float:
        return float(v.detach().double().cpu().item())

    return {
        "threshold": float(threshold),
        "cost_bps": float(cost_bps),
        "n_bars": int(n),
        "bars_per_year": float(bars_per_year),
        "n_position_changes": int(n_trades.item()),
        "exposure": f(avg_abs_pos),
        "gross_total_return": f(gross.sum()),
        "total_return": f(total_return),
        "annual_return": f(ann_return),
        "annual_vol": f(ann_vol),
        "sharpe": f(sharpe),
        "gross_sharpe": f(gross_sharpe),
        "max_drawdown": f(max_dd),
        "calmar": f(calmar),
        "t_stat": f(t_stat),
        "hit_rate": f(hit_rate),
        "mean_bp_per_bar": f(mean_net * 1e4),
        "turnover_per_bar": f(turnover.mean()),
    }


def full_evaluation(
    logits: torch.Tensor,
    y: torch.Tensor,
    fwd_ret: torch.Tensor,
    bars_per_year: float,
    threshold: float,
    cost_bps: float,
    cost_grid: list[float],
    threshold_grid: list[float],
    risk_free: float = 0.0,
) -> dict:
    """Classification + headline backtest + cost/threshold sensitivity grids (GPU)."""
    p_up = torch.sigmoid(assert_cuda(logits.float(), "logits").double())
    out = {
        "classification": classification_metrics(logits, y),
        "backtest": backtest(p_up, fwd_ret, threshold, cost_bps, bars_per_year, risk_free),
        "cost_sensitivity": [
            backtest(p_up, fwd_ret, threshold, c, bars_per_year, risk_free) for c in cost_grid
        ],
        "threshold_sensitivity": [
            backtest(p_up, fwd_ret, th, cost_bps, bars_per_year, risk_free) for th in threshold_grid
        ],
    }
    return out
