"""GPU evaluation for multi-horizon forecasts: accuracy, skill and block backtests."""

from __future__ import annotations

import math

import torch

from ..env import assert_cuda

_EPS = 1e-12


def _f(v) -> float:
    return float(v.detach().double().cpu().item())


def _corr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(_EPS)


@torch.no_grad()
def forecast_metrics(pred: torch.Tensor, y: torch.Tensor) -> dict:
    """pred, y: (N, H) tensors of per-step log returns in bps on CUDA."""
    pred = assert_cuda(pred.float(), "pred").double()
    y = assert_cuda(y.float(), "y").double()
    N, H = pred.shape
    err = pred - y
    sq_err = err * err
    mse_steps = sq_err.mean(dim=0)                  # (H,)
    mse_zero_steps = (y * y).mean(dim=0)            # (H,)
    rmse_steps = mse_steps.sqrt()
    mae_steps = err.abs().mean(dim=0)

    nonzero = y != 0
    dir_ok = (torch.sign(pred) == torch.sign(y)) & nonzero
    dir_steps = dir_ok.sum(dim=0).double() / nonzero.sum(dim=0).clamp_min(1).double()
    dir_overall = dir_ok.sum().double() / nonzero.sum().clamp_min(1).double()

    mse = sq_err.mean()
    mse_zero = (y * y).mean()
    skill_overall = 1.0 - mse / mse_zero.clamp_min(_EPS)
    skill_steps = 1.0 - mse_steps / mse_zero_steps.clamp_min(_EPS)

    # cumulative paths (predicted vs realised log return from t to t+k, in bps)
    pc = pred.cumsum(dim=1)
    yc = y.cumsum(dim=1)
    focus = sorted({k for k in (0, 4, 9, 19, 49, H - 1) if 0 <= k < H})
    cum_corr = {str(k + 1): _f(_corr(pc[:, k], yc[:, k])) for k in focus}

    return {
        "n_samples": int(N),
        "horizon": int(H),
        "rmse_bps": _f(mse.sqrt()),
        "mae_bps": _f(err.abs().mean()),
        "rmse_zero_bps": _f(mse_zero.sqrt()),
        "skill_vs_zero": _f(skill_overall),
        "dir_acc_overall": _f(dir_overall),
        "dir_acc_step1": _f(dir_steps[0]),
        "dir_acc_step100": _f(dir_steps[-1]),
        "cum_corr_by_horizon": cum_corr,
        "per_step": {
            "rmse_bps": rmse_steps.tolist(),
            "rmse_zero_bps": mse_zero_steps.sqrt().tolist(),
            "mae_bps": mae_steps.tolist(),
            "dir_acc": dir_steps.tolist(),
            "skill_vs_zero": skill_steps.tolist(),
        },
    }


@torch.no_grad()
def block_backtest(
    pred_bps: torch.Tensor,
    real_bps: torch.Tensor,
    k: int,
    blocks_per_year: float,
    threshold_bps: float = 0.0,
    cost_bps: float = 0.6,
    risk_free: float = 0.0,
) -> dict:
    """Non-overlapping block strategy from the H-step forecast.

    Each block lasts k bars. At the start of the block, if the predicted cumulative
    return over the next k bars is above +threshold -> long, below -threshold -> short,
    else flat. Net block return = position * realised k-bar return - 2*|position|*cost_bps
    (cost charged on entry and exit inside the block).
    """
    pred = assert_cuda(pred_bps, "pred_bps").double()
    real = assert_cuda(real_bps, "real_bps").double()
    n = pred.numel()
    pos = torch.where(pred > threshold_bps, 1.0, torch.where(pred < -threshold_bps, -1.0, 0.0))
    cost = pos.abs() * (2.0 * cost_bps / 1e4)
    gross = pos * (real / 1e4)
    net = gross - cost

    eq = torch.cat([torch.ones(1, dtype=torch.float64, device=net.device), torch.cumprod(1.0 + net, 0)])
    total_return = eq[-1] - 1.0
    max_dd = (eq / torch.cummax(eq, dim=0).values - 1.0).min()
    mean = net.mean()
    std = net.std(unbiased=True) if n > 1 else torch.tensor(float("nan"), device=net.device)
    rf_block = risk_free / blocks_per_year if blocks_per_year > 0 else 0.0
    excess = net - rf_block
    sharpe = (
        excess.mean() / excess.std(unbiased=True).clamp_min(_EPS) * math.sqrt(blocks_per_year)
        if n > 1 and blocks_per_year > 0
        else torch.tensor(float("nan"), device=net.device)
    )
    ann_return = (
        (1.0 + total_return).clamp_min(_EPS) ** (blocks_per_year / n) - 1.0
        if n > 0 and blocks_per_year > 0
        else torch.tensor(float("nan"), device=net.device)
    )
    ann_vol = std * math.sqrt(blocks_per_year) if n > 1 else torch.tensor(float("nan"), device=net.device)
    t_stat = mean / (std / math.sqrt(n)) if n > 1 else torch.tensor(float("nan"), device=net.device)
    calmar = ann_return / max_dd.abs().clamp_min(_EPS) if n > 0 else torch.tensor(float("nan"), device=net.device)
    active = pos != 0
    hit_rate = (
        ((pos[active] * real[active]) > 0).double().mean()
        if bool(active.any())
        else torch.tensor(float("nan"), device=net.device)
    )
    gross_std = gross.std(unbiased=True) if n > 1 else torch.tensor(float("nan"), device=net.device)
    gross_sharpe = (
        gross.mean() / gross_std.clamp_min(_EPS) * math.sqrt(blocks_per_year)
        if n > 1
        else torch.tensor(float("nan"), device=net.device)
    )
    return {
        "k_bars": int(k),
        "n_blocks": int(n),
        "blocks_per_year": float(blocks_per_year),
        "threshold_bps": float(threshold_bps),
        "cost_bps": float(cost_bps),
        "exposure": _f(pos.abs().mean()),
        "n_trades": int((pos != 0).sum().item()),
        "gross_total_return": _f(gross.sum()),
        "total_return": _f(total_return),
        "annual_return": _f(ann_return),
        "annual_vol": _f(ann_vol),
        "sharpe": _f(sharpe),
        "gross_sharpe": _f(gross_sharpe),
        "max_drawdown": _f(max_dd),
        "calmar": _f(calmar),
        "t_stat": _f(t_stat),
        "hit_rate": _f(hit_rate),
        "mean_bps_per_block": _f(mean * 1e4),
    }


@torch.no_grad()
def block_series(pred: torch.Tensor, y: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build non-overlapping block forecasts / realised returns (both in bps) for horizon k.

    pred, y: (N, H) per-step forecasts / targets in bps. N samples are consecutive bars.
    For each aligned block of k samples, the forecast is the predicted cumulative return
    over its first k steps; the realised value is the sum of all k*h? -> k bars of the
    first sample = sum of y over the k bars of the block.
    """
    N = pred.shape[0]
    nb = N // k
    m = nb * k
    pred_k = pred[:m, :k].sum(dim=1).reshape(nb, k)[:, 0]       # forecast at block start
    real_k = y[:m, :k].sum(dim=1).reshape(nb, k)[:, 0]          # realised return of that same block
    return pred_k, real_k


@torch.no_grad()
def evaluate_forecasts(pred: torch.Tensor, y: torch.Tensor, bars_per_year: float, cfg) -> dict:
    """Full out-of-sample report: accuracy/skill + block strategies + sensitivity grids."""
    pred = assert_cuda(pred, "pred")
    y = assert_cuda(y, "y")
    H = int(pred.shape[1])
    cost = float(cfg.eval.cost_bps)
    thresh = float(cfg.eval.get("threshold_bps", 0.0))
    rf = float(cfg.eval.get("sharpe_risk_free", 0.0))

    metrics = forecast_metrics(pred, y)
    block_strategies = {}
    for k in [int(x) for x in cfg.eval.block_horizons]:
        if k > H or k < 1:
            continue
        pk, rk = block_series(pred, y, k)
        block_strategies[str(k)] = block_backtest(
            pk, rk, k, bars_per_year / k, threshold_bps=thresh, cost_bps=cost, risk_free=rf
        )

    k_main = min(H, max([int(x) for x in cfg.eval.block_horizons if int(x) <= H] or [H]))
    pk, rk = block_series(pred, y, k_main)
    cost_sensitivity = [
        block_backtest(pk, rk, k_main, bars_per_year / k_main, threshold_bps=thresh,
                       cost_bps=float(c), risk_free=rf)
        for c in cfg.eval.cost_grid
    ]
    threshold_sensitivity = [
        block_backtest(pk, rk, k_main, bars_per_year / k_main, threshold_bps=float(t),
                       cost_bps=cost, risk_free=rf)
        for t in cfg.eval.threshold_grid_bps
    ]
    return {
        "metrics": metrics,
        "block_strategies": block_strategies,
        "sensitivity_k": k_main,
        "cost_sensitivity": cost_sensitivity,
        "threshold_sensitivity": threshold_sensitivity,
    }


def training_metrics(pred: torch.Tensor, y: torch.Tensor) -> dict:
    """Cheap scalar metrics printed during training/validation."""
    pred = assert_cuda(pred.float(), "pred").double()
    y = assert_cuda(y.float(), "y").double()
    err = pred - y
    mse = (err * err).mean()
    mse_zero = (y * y).mean()
    nz = y != 0
    dir_acc = (((torch.sign(pred) == torch.sign(y)) & nz).sum() / nz.sum().clamp_min(1)).double()
    corr_last = _corr(pred.sum(dim=1), y.sum(dim=1))
    return {
        "rmse_bps": _f(mse.sqrt()),
        "rmse_zero_bps": _f(mse_zero.sqrt()),
        "skill_vs_zero": _f(1.0 - mse / mse_zero.clamp_min(_EPS)),
        "dir_acc": _f(dir_acc),
        "cum_corr_H": _f(corr_last),
    }
