"""Train an FX direction model from scratch on the GPU.

Example:
    python -m fxtrade.train --config configs/transformer_1h.yaml
    python -m fxtrade.train --config configs/transformer_1h.yaml --set train.epochs=2 --run-name smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from .config import Config, load_config
from .data.dataset import PreparedData, gather_windows, prepare_dataset
from .env import ARTIFACT_DIR, ROOT, assert_cuda, local_path, require_cuda, set_seed
from .metrics import backtest, classification_metrics, full_evaluation
from .models import build_model, count_parameters
from .plots import plot_equity, plot_training_curves


# --------------------------------------------------------------------------- #
# Core loops (GPU only)
# --------------------------------------------------------------------------- #
def train_one_epoch(model, ds: PreparedData, idx, cfg, optimizer, scheduler, device) -> dict:
    model.train()
    batch_size = int(cfg.train.batch_size)
    amp = bool(cfg.train.amp)
    order = idx[torch.randperm(idx.numel(), device=device)]
    total_loss, correct, seen = 0.0, 0, 0
    for batch in order.split(batch_size):
        xb = assert_cuda(gather_windows(ds.X, batch, ds.window), "xb")
        yb = assert_cuda(ds.y[batch], "yb")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits.float(), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip))
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = int(batch.numel())
        total_loss += float(loss.item()) * bs
        with torch.no_grad():
            correct += int(((logits.float() >= 0.0).to(yb.dtype) == yb).sum().item())
        seen += bs
    return {"loss": total_loss / max(seen, 1), "acc": correct / max(seen, 1)}


@torch.no_grad()
def predict_logits(model, ds: PreparedData, idx, cfg, device) -> torch.Tensor:
    """Return raw logits for the given sample indices (batched, GPU-only)."""
    model.eval()
    amp = bool(cfg.train.amp)
    batch_size = max(int(cfg.train.batch_size), 1024)
    outs = []
    for batch in idx.split(batch_size):
        xb = assert_cuda(gather_windows(ds.X, batch, ds.window), "xb")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(xb)
        outs.append(assert_cuda(logits.float(), "logits").contiguous())
    if not outs:
        return torch.empty(0, device=device)
    return torch.cat(outs)


@torch.no_grad()
def evaluate_split(model, ds: PreparedData, split: str, cfg, device) -> dict:
    idx = ds.split_indices[split]
    logits = predict_logits(model, ds, idx, cfg, device)
    y = ds.y[idx]
    fwd = ds.fwd_ret[idx]
    loss = float(F.binary_cross_entropy_with_logits(logits, y).item())
    cls = classification_metrics(logits, y)
    p_up = torch.sigmoid(logits.double())
    bt = backtest(
        p_up, fwd,
        threshold=float(cfg.eval.threshold),
        cost_bps=float(cfg.eval.cost_bps),
        bars_per_year=ds.bars_per_year[split],
        risk_free=float(cfg.eval.get("sharpe_risk_free", 0.0)),
    )
    return {"loss": loss, "logits": logits, "classification": cls, "backtest": bt}


# --------------------------------------------------------------------------- #
# Run directory / logging helpers
# --------------------------------------------------------------------------- #
def make_run_dir(cfg, explicit_name: str | None, overwrite: bool) -> Path:
    base = local_path(cfg.output.dir)
    if explicit_name:
        name = explicit_name
    elif cfg.output.get("run_name"):
        name = str(cfg.output.run_name)
    else:
        name = (
            f"{str(cfg.model.name).lower()}_{cfg.data.target_pair}_{cfg.data.interval}"
            f"_w{cfg.data.window}_h{cfg.data.horizon}_s{cfg.seed}"
        )
    run_dir = base / name
    if run_dir.exists() and not overwrite:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        run_dir = base / f"{name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def append_jsonl(path: Path, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def lr_lambda_factory(total_steps: int, warmup_frac: float, min_lr_frac: float):
    warmup = max(1, int(total_steps * warmup_frac))

    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_frac + (1.0 - min_lr_frac) * cosine

    return fn


def save_checkpoint(path: Path, model, cfg, ds: PreparedData, epoch: int, val: dict) -> None:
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
        "epoch": int(epoch),
        "val_loss": float(val["loss"]),
        "val_classification": val["classification"],
        "val_backtest": val["backtest"],
    }
    torch.save(payload, path)


def _fmt(x: float, nd: int = 4) -> str:
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- #
# Main training flow
# --------------------------------------------------------------------------- #
def run_training(cfg: Config, args) -> Path:
    set_seed(int(cfg.seed))
    device = require_cuda()
    if str(cfg.model.name).lower() in ("lstm", "gru"):
        # cuDNN RNN teardown crashes on Windows with torch 2.16+cu132; the native
        # CUDA RNN kernels are equally GPU-only and stable (slightly slower).
        torch.backends.cudnn.enabled = False
    run_dir = make_run_dir(cfg, args.run_name, args.overwrite)
    metrics_path = run_dir / "metrics.jsonl"
    print(f"[run] {run_dir}")
    print(f"[gpu] {torch.cuda.get_device_name(0)}  torch={torch.__version__}")

    # Persist config before training starts.
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)

    ds = prepare_dataset(cfg)
    assert_cuda(ds.X, "X")

    model = build_model(cfg, ds.n_features).to(device)
    n_params = count_parameters(model)
    print(f"[model] {cfg.model.name}: {n_params:,} trainable parameters  input=(B,{ds.window},{ds.n_features})")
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
        optimizer, lr_lambda_factory(total_steps, float(cfg.train.warmup_frac), float(cfg.train.min_lr_frac))
    )

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    bad_epochs = 0
    patience = int(cfg.train.early_stopping_patience)
    min_epochs = int(cfg.train.min_epochs)
    t_start = time.time()

    print(f"\n{'ep':>3} {'lr':>9} {'tr_loss':>8} {'tr_acc':>7} {'va_loss':>8} {'va_acc':>7} {'va_bacc':>7} "
          f"{'va_auc':>7} {'va_shp':>7} {'sec':>5}")
    for epoch in range(1, epochs + 1):
        epoch_t0 = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        tr = train_one_epoch(model, ds, train_idx, cfg, optimizer, scheduler, device)
        va = evaluate_split(model, ds, "val", cfg, device)
        secs = time.time() - epoch_t0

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
            "train_acc": tr["acc"],
            "val_loss": va["loss"],
            "val_acc": va["classification"]["accuracy"],
            "val_bacc": va["classification"]["balanced_accuracy"],
            "val_auc": va["classification"]["auc"],
            "val_brier": va["classification"]["brier"],
            "val_sharpe": va["backtest"]["sharpe"],
            "val_total_return": va["backtest"]["total_return"],
            "seconds": secs,
            "improved": improved,
        }
        history.append(rec)
        append_jsonl(metrics_path, rec)
        print(
            f"{epoch:3d} {lr_now:9.2e} {tr['loss']:8.4f} {tr['acc']:7.4f} {va['loss']:8.4f} "
            f"{rec['val_acc']:7.4f} {rec['val_bacc']:7.4f} {rec['val_auc']:7.4f} "
            f"{rec['val_sharpe']:7.2f} {secs:5.1f}"
            + (" *" if improved else "")
        )

        # Keep 'last' checkpoint for every epoch (overwritten).
        save_checkpoint(run_dir / "last.pt", model, cfg, ds, epoch, va)

        if epoch >= min_epochs and bad_epochs >= patience:
            print(f"[early-stop] no val improvement for {patience} epochs (best epoch {best_epoch})")
            break

    train_seconds = time.time() - t_start
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    # ---- reload best checkpoint and evaluate on the held-out test split -----
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    test_idx = ds.split_indices["test"]
    evaluation = evaluate_split(model, ds, "test", cfg, device)
    logits = evaluation["logits"]
    y_test = ds.y[test_idx]
    fwd_test = ds.fwd_ret[test_idx]
    p_up = torch.sigmoid(logits.double())

    full_eval = full_evaluation(
        logits, y_test, fwd_test,
        bars_per_year=ds.bars_per_year["test"],
        threshold=float(cfg.eval.threshold),
        cost_bps=float(cfg.eval.cost_bps),
        cost_grid=[float(c) for c in cfg.eval.cost_grid],
        threshold_grid=[float(t) for t in cfg.eval.threshold_grid],
        risk_free=float(cfg.eval.get("sharpe_risk_free", 0.0)),
    )

    # ---- persist predictions for the paper ---------------------------------
    threshold = float(cfg.eval.threshold)
    cost_bps = float(cfg.eval.cost_bps)
    pos = torch.where(p_up > 0.5 + threshold, 1.0, torch.where(p_up < 0.5 - threshold, -1.0, 0.0))
    prev = torch.cat([torch.zeros(1, dtype=torch.float64, device=device), pos[:-1]])
    turnover = (pos - prev).abs()
    net = pos * fwd_test.double() - turnover * (cost_bps / 1e4)
    equity = torch.cumprod(1.0 + net, 0)
    bh = torch.cumprod(1.0 + fwd_test.double(), 0)

    test_ts = ds.timestamps[test_idx]
    pred_df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(test_ts.cpu().numpy(), unit="s"),
            "p_up": p_up.cpu().numpy(),
            "y": y_test.cpu().numpy().astype(int),
            "fwd_ret": fwd_test.cpu().numpy(),
            "position": pos.cpu().numpy(),
            "net_ret": net.cpu().numpy(),
            "equity": equity.cpu().numpy(),
            "buy_hold_equity": bh.cpu().numpy(),
        }
    )
    pred_df.to_parquet(run_dir / "test_predictions.parquet", index=False)

    # ---- plots ---------------------------------------------------------------
    plot_training_curves(
        history, run_dir / "training_curves.png",
        title=f"{cfg.model.name} | {ds.target_pair} {ds.interval} | best epoch {best_epoch}",
    )
    plot_equity(
        pred_df, run_dir / "test_equity.png",
        title=f"Test period {pred_df['timestamp'].iloc[0]} .. {pred_df['timestamp'].iloc[-1]} | "
              f"{cfg.model.name} ({cost_bps:g} bps)",
        cost_bps=cost_bps,
    )

    # ---- final results file --------------------------------------------------
    results = {
        "run_dir": str(run_dir),
        "model": str(cfg.model.name),
        "n_parameters": int(n_params),
        "best_epoch": int(best_epoch),
        "epochs_run": len(history),
        "train_seconds": train_seconds,
        "best_val_loss": best_val_loss,
        "val_best": {
            "classification": ckpt["val_classification"],
            "backtest": ckpt["val_backtest"],
        },
        "test": {
            "loss": evaluation["loss"],
            "classification": full_eval["classification"],
            "backtest": full_eval["backtest"],
            "cost_sensitivity": full_eval["cost_sensitivity"],
            "threshold_sensitivity": full_eval["threshold_sensitivity"],
        },
        "data": ds.summary(),
        "config": cfg.to_dict(),
    }
    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    cb = full_eval["backtest"]
    cc = full_eval["classification"]
    print("\n=== Test results (best checkpoint, epoch %d) ===" % best_epoch)
    print(f"classification : accuracy={_fmt(cc['accuracy'])}  balanced_acc={_fmt(cc['balanced_accuracy'])}  "
          f"AUC={_fmt(cc['auc'])}  brier={_fmt(cc['brier'])}  logloss={_fmt(cc['logloss'])}")
    print(f"trading @ {cost_bps:g} bps: total_return={_fmt(cb['total_return'])}  ann_return={_fmt(cb['annual_return'])}  "
          f"ann_vol={_fmt(cb['annual_vol'])}  Sharpe={_fmt(cb['sharpe'], 3)}  maxDD={_fmt(cb['max_drawdown'])}")
    print(f"               hit_rate={_fmt(cb['hit_rate'])}  exposure={_fmt(cb['exposure'])}  "
          f"position_changes={cb['n_position_changes']}  t_stat={_fmt(cb['t_stat'], 2)}")
    print(f"[saved] {run_dir / 'results.json'}")
    print(f"[saved] {run_dir / 'test_predictions.parquet'}")
    return run_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train an FX model from scratch (GPU-only).")
    parser.add_argument("--config", required=True, help="YAML config path (merged over configs/default.yaml)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="override train.epochs")
    parser.add_argument("--overwrite", action="store_true", help="allow writing into an existing run directory")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    run_training(cfg, args)


if __name__ == "__main__":
    main()
