"""Train a from-scratch GPU model that forecasts the next H candles (next-100 by default).

The model sees the last `data.window` candles of all pairs and outputs H per-candle
log returns (in basis points) for the target pair:

    pred[:, j]  ~=  1e4 * log(close[t+1+j] / close[t+j])

Example:
    python scripts\\train_forecast.py --config configs\\forecast_default.yaml ^
        --set data.interval=1h --run-name forecast_transformer_1h
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from ..config import Config, load_config
from ..env import ROOT, assert_cuda, local_path, require_cuda, set_seed
from .dataset import ForecastData, gather_windows, prepare_forecast_dataset
from .metrics import block_series, evaluate_forecasts, training_metrics
from .models import build_forecast_model, count_parameters
from .plots import plot_block_equity, plot_step_metrics, plot_training


# --------------------------------------------------------------------------- #
# GPU loops
# --------------------------------------------------------------------------- #
def train_one_epoch(model, ds: ForecastData, idx, cfg, optimizer, scheduler, device) -> dict:
    model.train()
    batch_size = int(cfg.train.batch_size)
    amp = bool(cfg.train.amp)
    beta = float(cfg.train.get("huber_beta", 1.0))
    order = idx[torch.randperm(idx.numel(), device=device)]
    total_loss, seen = 0.0, 0
    for batch in order.split(batch_size):
        xb = assert_cuda(gather_windows(ds.X, batch, ds.window), "xb")
        yb = assert_cuda(ds.Y[batch], "yb")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            pred = model(xb)
            loss = F.smooth_l1_loss(pred.float(), yb.float(), beta=beta)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = int(batch.numel())
        total_loss += float(loss.item()) * bs
        seen += bs
    return {"loss": total_loss / max(seen, 1)}


@torch.no_grad()
def predict_forecasts(model, ds: ForecastData, idx, cfg, device) -> torch.Tensor:
    """Batched GPU inference -> (N, H) predicted per-step returns in bps (float32, CUDA)."""
    model.eval()
    amp = bool(cfg.train.amp)
    batch_size = max(int(cfg.train.batch_size), 1024)
    outs: list[torch.Tensor] = []
    for batch in idx.split(batch_size):
        xb = assert_cuda(gather_windows(ds.X, batch, ds.window), "xb")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            pred = model(xb)
        outs.append(assert_cuda(pred.float(), "pred").contiguous())
    return torch.cat(outs) if outs else torch.empty(0, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate_split(model, ds: ForecastData, split: str, cfg, device) -> dict:
    idx = ds.split_indices[split]
    pred = predict_forecasts(model, ds, idx, cfg, device)
    y = ds.Y[idx]
    loss = float(F.smooth_l1_loss(pred, y, beta=float(cfg.train.get("huber_beta", 1.0))).item())
    tm = training_metrics(pred, y)
    tm["loss"] = loss
    return {"pred": pred, "y": y, "metrics": tm, "loss": loss}


# --------------------------------------------------------------------------- #
# Run dir / checkpoint helpers
# --------------------------------------------------------------------------- #
def make_run_dir(cfg, explicit_name: str | None, overwrite: bool) -> Path:
    base = local_path(cfg.output.dir)
    if explicit_name:
        name = explicit_name
    elif cfg.output.get("run_name"):
        name = str(cfg.output.run_name)
    else:
        name = (
            f"forecast_{str(cfg.model.name).lower()}_{cfg.data.target_pair}_{cfg.data.interval}"
            f"_w{cfg.data.window}_h{cfg.data.horizon}_s{cfg.seed}"
        )
    run_dir = base / name
    if run_dir.exists() and not overwrite:
        run_dir = base / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _lr_lambda(total_steps: int, warmup_frac: float, min_lr_frac: float):
    warmup = max(1, int(total_steps * warmup_frac))

    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(max(float(step - warmup) / float(max(1, total_steps - warmup)), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_frac + (1.0 - min_lr_frac) * cosine

    return fn


def save_checkpoint(path: Path, model, cfg, ds: ForecastData, epoch: int, val: dict) -> None:
    payload = {
        "model_state": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "model_name": str(cfg.model.name),
        "model_cfg": cfg.model.to_dict(),
        "config": cfg.to_dict(),
        "feature_names": list(ds.feature_names),
        "norm_mean": ds.norm_mean.detach().clone(),
        "norm_std": ds.norm_std.detach().clone(),
        "window": ds.window,
        "horizon": ds.horizon,
        "target_pair": ds.target_pair,
        "interval": ds.interval,
        "source": ds.source,
        "epoch": int(epoch),
        "val_loss": float(val["loss"]),
        "val_metrics": val["metrics"],
    }
    torch.save(payload, path)


def _f(x) -> float:
    return float(x.detach().double().cpu().item()) if isinstance(x, torch.Tensor) else float(x)


def _fmt(x, nd: int = 4) -> str:
    if x is None:
        return "nan"
    x = float(x)
    return "nan" if math.isnan(x) else f"{x:.{nd}f}"


def _append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Main flow
# --------------------------------------------------------------------------- #
def run_training(cfg: Config, args) -> Path:
    set_seed(int(cfg.seed))
    device = require_cuda()
    if str(cfg.model.name).lower() in ("lstm", "gru"):
        # cuDNN RNN teardown crashes on Windows with torch 2.16+cu132; native CUDA
        # RNN kernels are equally GPU-only and stable.
        torch.backends.cudnn.enabled = False
    run_dir = make_run_dir(cfg, args.run_name, args.overwrite)
    metrics_path = run_dir / "metrics.jsonl"
    print(f"[run] {run_dir}")
    print(f"[gpu] {torch.cuda.get_device_name(0)}  torch={torch.__version__}")

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)

    ds = prepare_forecast_dataset(cfg)
    assert_cuda(ds.X, "X")
    device = ds.X.device

    model = build_forecast_model(cfg, ds.n_features, ds.horizon).to(device)
    n_params = count_parameters(model)
    print(
        f"[model] {cfg.model.name}: {n_params:,} trainable parameters  "
        f"input=(B,{ds.window},{ds.n_features}) -> output=(B,{ds.horizon}) per-step bps"
    )
    assert all(p.device.type == "cuda" for p in model.parameters()), "model has CPU parameters"

    epochs = int(args.epochs) if args.epochs is not None else int(cfg.train.epochs)
    batch_size = int(cfg.train.batch_size)
    train_idx = ds.split_indices["train"]
    steps_per_epoch = math.ceil(train_idx.numel() / batch_size)
    total_steps = epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg.train.lr), weight_decay=float(cfg.train.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _lr_lambda(total_steps, float(cfg.train.get("warmup_frac", 0.05)), float(cfg.train.get("min_lr_frac", 0.02))),
    )

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    patience = int(cfg.train.early_stopping_patience)
    min_epochs = int(cfg.train.get("min_epochs", 3))
    t_start = time.time()

    print(
        f"\n{'ep':>3} {'lr':>9} {'tr_loss':>8} {'va_loss':>8} {'va_rmse':>8} {'va_skill':>8} "
        f"{'va_dir':>7} {'va_corrH':>8} {'sec':>5}"
    )
    for epoch in range(1, epochs + 1):
        epoch_t0 = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        tr = train_one_epoch(model, ds, train_idx, cfg, optimizer, scheduler, device)
        va = evaluate_split(model, ds, "val", cfg, device)
        secs = time.time() - epoch_t0
        vm = va["metrics"]

        improved = va["loss"] < best_val_loss - 1e-5
        if improved:
            best_val_loss = va["loss"]
            best_epoch = epoch
            bad_epochs = 0
            save_checkpoint(run_dir / "best.pt", model, cfg, ds, epoch, va)
        else:
            bad_epochs += 1

        rec = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "val_rmse_bps": vm["rmse_bps"],
            "val_rmse_zero_bps": vm["rmse_zero_bps"],
            "val_skill": vm["skill_vs_zero"],
            "val_dir_acc": vm["dir_acc"],
            "val_cum_corr_H": vm["cum_corr_H"],
            "seconds": secs,
            "improved": improved,
        }
        history.append(rec)
        _append_jsonl(metrics_path, rec)
        print(
            f"{epoch:3d} {lr_now:9.2e} {tr['loss']:8.4f} {va['loss']:8.4f} {vm['rmse_bps']:8.3f} "
            f"{vm['skill_vs_zero']:8.4f} {vm['dir_acc']:7.4f} {vm['cum_corr_H']:8.4f} {secs:5.1f}"
            + (" *" if improved else "")
        )
        save_checkpoint(run_dir / "last.pt", model, cfg, ds, epoch, va)
        if epoch >= min_epochs and bad_epochs >= patience:
            print(f"[early-stop] no val improvement for {patience} epochs (best epoch {best_epoch})")
            break

    train_seconds = time.time() - t_start
    pd_history = history
    pd.DataFrame(pd_history).to_csv(run_dir / "history.csv", index=False)

    # ---- reload best checkpoint, evaluate on held-out test split ------------
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_idx = ds.split_indices["test"]
    pred_test = predict_forecasts(model, ds, test_idx, cfg, device)   # (N, H) CUDA
    y_test = ds.Y[test_idx]
    eval_res = evaluate_forecasts(pred_test, y_test, bars_per_year=ds.bars_per_year["test"], cfg=cfg)

    test_ts = ds.timestamps[test_idx].detach().cpu().numpy().astype("int64")
    pred_np = pred_test.detach().float().cpu().numpy()
    y_np = y_test.detach().float().cpu().numpy()
    np.savez_compressed(
        run_dir / "test_forecasts.npz",
        timestamps=test_ts,
        pred=pred_np,
        y=y_np,
    )

    # ---- plots --------------------------------------------------------------
    plot_training(pd_history, run_dir / "training_curves.png",
                  title=f"{cfg.model.name} | {ds.target_pair} {ds.interval} | H={ds.horizon} | best epoch {best_epoch}")
    plot_step_metrics(pred_np, y_np, run_dir / "step_metrics.png",
                      title=f"{cfg.model.name} | {ds.target_pair} {ds.interval} | next-{ds.horizon} candle forecast (test)")

    k_plot = int(eval_res["sensitivity_k"])
    thresh = float(cfg.eval.get("threshold_bps", 0.0))
    cost_bps = float(cfg.eval.cost_bps)
    pk, rk = block_series(pred_test, y_test, k_plot)
    pos = torch.where(pk > thresh, 1.0, torch.where(pk < -thresh, -1.0, 0.0))
    net = pos * rk.double() / 1e4 - pos.abs() * (2.0 * cost_bps / 1e4)
    bh = rk.double() / 1e4
    plot_block_equity(
        net.detach().cpu().numpy(), bh.detach().cpu().numpy(), k_plot, run_dir / "test_block_equity.png",
        title=f"Test {ds.target_pair} {ds.interval} | non-overlapping {k_plot}-bar blocks | "
              f"{cfg.model.name} | net of {cost_bps:g} bps/trade leg",
        cost_bps=cost_bps,
    )

    # ---- results ------------------------------------------------------------
    results = {
        "run_dir": str(run_dir),
        "model": str(cfg.model.name),
        "task": f"next-{ds.horizon}-candle forecast ({ds.interval})",
        "n_parameters": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": len(pd_history),
        "train_seconds": train_seconds,
        "best_val_loss": best_val_loss,
        "test": eval_res,
        "data": ds.summary(),
        "config": cfg.to_dict(),
    }
    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    m = eval_res["metrics"]
    print(f"\n=== Test results (best checkpoint, epoch {best_epoch}) | next {ds.horizon} candles of {ds.interval} ===")
    print(
        f"forecast       : RMSE={_fmt(m['rmse_bps'], 3)} bps (zero-forecast RMSE={_fmt(m['rmse_zero_bps'], 3)} bps)  "
        f"skill_vs_zero={_fmt(m['skill_vs_zero'])}  dir_acc={_fmt(m['dir_acc_overall'])}"
    )
    print(f"cumulative corr: {json.dumps(m['cum_corr_by_horizon'])}")
    for k, bt in eval_res["block_strategies"].items():
        print(
            f"block k={int(k):>3}   : ann_return={_fmt(bt['annual_return'])}  ann_vol={_fmt(bt['annual_vol'])}  "
            f"Sharpe={_fmt(bt['sharpe'], 3)}  gross_Sharpe={_fmt(bt['gross_sharpe'], 3)}  "
            f"maxDD={_fmt(bt['max_drawdown'])}  hit_rate={_fmt(bt['hit_rate'])}  t={_fmt(bt['t_stat'], 2)}  "
            f"exposure={_fmt(bt['exposure'])}"
        )
    print(f"[saved] {run_dir / 'results.json'}")
    print(f"[saved] {run_dir / 'test_forecasts.npz'}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a GPU model to forecast the next H FX candles.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "forecast_default.yaml"),
                        help="YAML config path (merged over configs/forecast_default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run directory")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides, base_path=ROOT / "configs" / "forecast_default.yaml")
    run_training(cfg, args)


if __name__ == "__main__":
    main()
