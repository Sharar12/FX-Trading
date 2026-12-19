"""Training / validation loop for the multi-timeframe model (GPU only)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from torch import nn

from ..config import Config
from ..env import local_path, require_cuda, set_seed
from .dataset import MTFDataset, MultiPairMTFDataset, prepare_dataset
from .evaluation import compute_losses, direction_index, evaluate_dataset, to_float_tree, training_settings
from .labels import direction_labels, forward_returns_bps
from .model import MultiTimeframeTransformer
from .trade import trade_settings


def _balance_direction_anchors(ds, cfg, anchors: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Resample training anchors to equal counts per direction class."""
    s = training_settings(cfg)
    n_classes = int(s["direction_classes"])
    _, h_idx = direction_index(cfg, ds.horizons)
    anchor = str(cfg.mtf.anchor)
    valid_anchors_parts: list[torch.Tensor] = []
    valid_labels_parts: list[torch.Tensor] = []
    for chunk in anchors.split(16384):
        lab = ds.gather_labels(chunk, with_trade=False)
        if anchor not in lab["labels"]:
            raise RuntimeError(f"{anchor}: store has no close prices; cannot balance direction sampling")
        rets = lab["labels"][anchor][:, h_idx].float()
        ok = lab["valid"][anchor][:, h_idx].bool()
        labels = direction_labels(rets, s["direction_cost_bps"])
        if ok.any():
            valid_anchors_parts.append(chunk.to(ds.device)[ok])
            valid_labels_parts.append(labels[ok])
    if not valid_anchors_parts:
        return anchors
    valid_anchors = torch.cat(valid_anchors_parts, dim=0)
    valid_labels = torch.cat(valid_labels_parts, dim=0)
    present = [c for c in range(n_classes) if bool((valid_labels == c).any().item())]
    if not present or int(valid_anchors.numel()) == 0:
        return anchors
    n = int(anchors.numel())
    base = n // len(present)
    rem = n - base * len(present)
    dev = anchors.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    parts: list[torch.Tensor] = []
    for j, c in enumerate(present):
        pool = valid_anchors[valid_labels == c]
        k = base + (1 if j < rem else 0)
        if k <= 0 or pool.numel() == 0:
            continue
        if int(pool.numel()) >= k:
            perm = torch.randperm(int(pool.numel()), device=dev, generator=gen)[:k]
            parts.append(pool[perm])
        else:
            pick = torch.randint(0, int(pool.numel()), (k,), device=dev, generator=gen)
            parts.append(pool[pick])
    if not parts:
        return anchors
    out = torch.cat(parts)
    perm = torch.randperm(out.numel(), device=dev, generator=gen)
    return out[perm].contiguous()


def _is_oom(exc: BaseException) -> bool:
    """True if an exception is a CUDA/host out-of-memory error."""
    if isinstance(exc, MemoryError):
        return True
    name = type(exc).__name__.lower()
    return "outofmemory" in name or "out of memory" in str(exc).lower()


def count_parameters(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters() if p.requires_grad)


def _resolve(path: str | Path) -> Path:
    return local_path(Path(path))


def _fmt_duration(seconds: float) -> str:
    """Format a duration as ``1h 02m``, ``3m 05s`` or ``12s``."""
    s = max(0, int(round(float(seconds))))
    if s >= 3600:
        return f"{s // 3600}h {(s % 3600) // 60:02d}m"
    if s >= 60:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s}s"


def build_model(ds: MTFDataset | MultiPairMTFDataset, cfg) -> MultiTimeframeTransformer:
    """Construct the MTF Transformer from ``cfg.mtf.model`` and dataset metadata."""
    m = cfg.mtf.get("model", {}) or {}
    feature_names = list(ds.feature_names)
    stores = [ds.store] if hasattr(ds, "store") else [d.store for d in ds.datasets]
    for st in stores:
        for tf in ds.timeframes:
            if list(st.timeframes[tf].feature_names) != feature_names:
                raise ValueError(f"{tf}: feature names differ from anchor timeframe; model expects identical columns")
    kwargs = dict(
        timeframes=ds.timeframes,
        lookbacks=ds.lookbacks,
        horizons=ds.horizons,
        feature_names=feature_names,
        anchor=ds.anchor,
        d_model=int(m.get("d_model", 128)),
        n_heads=int(m.get("n_heads", 4)),
        n_layers=int(m.get("n_layers", 3)),
        ff_dim=int(m.get("ff_dim", 256)),
        dropout=float(m.get("dropout", 0.1)),
        tokens_per_tf=int(m.get("tokens_per_tf", 32)),
        expert_hidden=int(m.get("expert_hidden", 128)),
        n_experts=int(m.get("n_experts", 7)),
        trade_head=bool(trade_settings(cfg)["enabled"]),
        direction_classes=2,
        n_pairs=len(ds.pairs),
        use_session=bool(m.get("use_session_features", False)),
    )
    return MultiTimeframeTransformer(**kwargs)


def _lr_lambda(total_steps: int, warmup_frac: float, min_lr_frac: float):
    total_steps = max(1, int(total_steps))
    warmup = max(1, int(round(total_steps * max(0.0, float(warmup_frac)))))
    min_frac = float(min_lr_frac)

    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = min(1.0, float(step - warmup) / float(max(1, total_steps - warmup)))
        if prog >= 1.0:
            return min_frac
        return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return fn


def save_checkpoint(
    path: Path,
    *,
    model: MultiTimeframeTransformer,
    cfg,
    ds: MTFDataset | MultiPairMTFDataset,
    epoch: int,
    val_metrics: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_kwargs": model.config_kwargs(),
            "epoch": int(epoch),
            "val_metrics": val_metrics,
            "cfg": cfg.to_dict(),
            "pair": ds.pair,
            "pairs": list(ds.pairs),
            "timeframes": ds.timeframes,
            "lookbacks": ds.lookbacks,
            "horizons": ds.horizons,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | None = None):
    """Rebuild the model and return ``(model, checkpoint, device)`` on CUDA."""
    dev = device if device is not None else require_cuda()
    if dev.type != "cuda":
        raise RuntimeError("MTF checkpoint loading is GPU-only")
    ckpt_path = _resolve(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {ckpt_path}. Run step2_train_validate.py first."
        )
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    kwargs = dict(ckpt["model_kwargs"])
    kwargs.setdefault("trade_head", any(str(k).startswith("trade_") for k in ckpt["model_state"].keys()))
    model = MultiTimeframeTransformer(**kwargs).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt, dev


def train_mtf(
    cfg,
    pair: str | list[str] | tuple[str, ...] | None = None,
    *,
    epochs: int | None = None,
    samples_per_epoch: int | None = None,
    eval_samples: int | None = None,
    run_name: str = "train_val",
    verbose: bool = True,
) -> dict:
    """Build dataset + model, train with chronological validation, save checkpoints.

    ``pair`` may be one pair name, a list/tuple of pairs (pooled multi-pair
    training), or ``None`` to use ``cfg.mtf.pairs``.
    """
    seed = int(cfg.research.get("seed", 1337))
    set_seed(seed)
    dev = require_cuda()
    tcfg = cfg.mtf.train
    training_settings(cfg)  # validates quantile/direction configuration early
    tset = trade_settings(cfg)

    if pair is None:
        pairs = [str(p).upper() for p in cfg.mtf.pairs]
    elif isinstance(pair, str):
        pairs = [pair.upper()]
    else:
        pairs = [str(p).upper() for p in pair]
    if not pairs:
        raise ValueError("at least one pair is required for training")
    ds = prepare_dataset(cfg, pairs=pairs, verbose=verbose)
    model = build_model(ds, cfg).to(dev)
    if not all(p.device.type == "cuda" for p in model.parameters()):
        raise RuntimeError("model has CPU parameters; GPU-only project")

    epochs = int(epochs if epochs is not None else tcfg.get("epochs", 12))
    n_train = int(samples_per_epoch if samples_per_epoch is not None else tcfg.get("samples_per_epoch", 12800))
    n_eval = int(eval_samples if eval_samples is not None else tcfg.get("eval_samples", 4096))
    batch_size = int(tcfg.get("batch_size", 32))
    eval_bs = int(tcfg.get("eval_batch_size", 64))
    amp = bool(tcfg.get("amp", True))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    patience = int(tcfg.get("early_stopping_patience", 8))  # <= 0 disables early stopping
    min_epochs = int(tcfg.get("min_epochs", 2))
    auto_fallback = bool(tcfg.get("auto_batch_fallback", True))
    min_batch_size = max(1, int(tcfg.get("min_batch_size", 4)))
    skip_nonfinite = bool(tcfg.get("skip_nonfinite", True))
    balanced_sampling = bool(tcfg.get("balanced_direction_sampling", False))
    log_every = int(tcfg.get("log_every_steps", 25))
    progress_every = float(tcfg.get("progress_every_seconds", 5.0))
    if epochs < 1 or n_train < 1 or batch_size < 1:
        raise ValueError("epochs, samples_per_epoch and batch_size must be >= 1")
    batch_size = max(batch_size, min_batch_size)
    eval_bs = max(eval_bs, min_batch_size)

    out_cfg = cfg.mtf.get("output", {}) or {}
    run_dir = _resolve(out_cfg.get("run_dir", "artifacts/mtf/train_val"))
    ckpt_dir = _resolve(out_cfg.get("checkpoint_dir", "checkpoints/mtf"))
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"

    steps_per_epoch = math.ceil(n_train / batch_size)
    total_batches = int(ds.split_anchors["train"].numel())
    eff_train = min(n_train, total_batches)
    steps_per_epoch = math.ceil(eff_train / batch_size)
    total_steps = epochs * steps_per_epoch

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg.get("lr", 3e-4)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        _lr_lambda(
            total_steps,
            float(tcfg.get("warmup_frac", 0.05)),
            float(tcfg.get("min_lr_frac", 0.05)),
        ),
    )

    if verbose:
        print(f"[model] total trainable parameters={count_parameters(model):,} | "
              f"timeframes={','.join(ds.timeframes)} "
              f"| pairs={len(ds.pairs)} | session_features={bool(getattr(model, 'use_session', False))} "
              f"| lookback={ds.lookbacks[ds.anchor]} -> horizon={ds.horizons[ds.anchor]} candles")
        print(f"[data] {', '.join(ds.pairs)}: train={int(ds.split_anchors['train'].numel()):,} "
              f"val={int(ds.split_anchors['val'].numel()):,} "
              f"test={int(ds.split_anchors['test'].numel()):,} anchors total")
        print(f"[train] epochs={epochs} samples/epoch={eff_train:,} batch={batch_size} "
              f"steps/epoch={steps_per_epoch} lr={float(tcfg.get('lr', 3e-4)):.2e}")
        print(f"[out] {best_path}")
        if tset["enabled"]:
            print(f"[trade] TP +{tset['tp_bps']:.2f} / SL -{tset['sl_bps']:.2f} bps over "
                  f"{tset['horizon_candles']} candles | cost {tset['cost_bps']:.2f} bps")
        print(f"\n{'ep':>3} {'lr':>9} {'tr_loss':>8} {'va_loss':>8} {'va_acc':>7} {'va_auc':>7} {'steps':>6} {'sec':>6}", flush=True)

    # Persist the exact merged config next to the run artifacts.
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
    metrics_jsonl = run_dir / "metrics.jsonl"
    metrics_jsonl.write_text("", encoding="utf-8")

    history: list[dict] = []
    best_val_loss = float("inf")
    best_epoch = -1
    best_val_metrics: dict | None = None
    bad_epochs = 0
    t_start = time.time()
    lr_now = float(optimizer.param_groups[0]["lr"])
    cur_batch_size = int(batch_size)
    cur_eval_bs = int(eval_bs)
    oom_fallbacks = 0
    skipped_batches = 0

    def _f(v) -> float:
        return float("nan") if v is None else float(v)

    def _p(v, nd: int, signed: bool = False) -> str:
        return "n/a" if v is None else (f"{float(v):+.{nd}f}" if signed else f"{float(v):.{nd}f}")

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        lr_now = float(optimizer.param_groups[0]["lr"])
        # Fresh deterministic training subset for this epoch.
        anchors = ds.sample_anchors("train", eff_train, seed=seed * 1000 + epoch)
        g = torch.Generator(device=dev).manual_seed(seed * 2000 + epoch)
        anchors = anchors[torch.randperm(anchors.numel(), device=dev, generator=g)]
        if balanced_sampling:
            anchors = _balance_direction_anchors(ds, cfg, anchors, seed=seed * 3000 + epoch)

        model.train()
        acc: dict[str, float] = {"loss": 0.0}
        seen = 0
        steps_run = 0
        ep_step_t0 = time.time()
        last_progress = ep_step_t0
        idx = 0
        n_anchors = int(anchors.numel())
        while idx < n_anchors:
            chunk = anchors[idx : idx + cur_batch_size]
            b = int(chunk.numel())
            try:
                batch = ds.gather_batch(chunk)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                    raw_out = model(
                        batch["windows"],
                        pair_id=batch.get("pair_id"),
                        session=batch.get("session"),
                    )
                out = to_float_tree(raw_out)
                loss, parts = compute_losses(out, batch, cfg, ds.horizons)
            except Exception as exc:  # noqa: BLE001 - handle CUDA OOM gracefully
                if _is_oom(exc) and auto_fallback and cur_batch_size > min_batch_size:
                    torch.cuda.empty_cache()
                    optimizer.zero_grad(set_to_none=True)
                    old_bs = cur_batch_size
                    cur_batch_size = max(min_batch_size, cur_batch_size // 2)
                    oom_fallbacks += 1
                    if verbose:
                        print(f"[anti-crash] CUDA OOM: batch {old_bs} -> {cur_batch_size}, retrying batch", flush=True)
                    continue
                raise

            if not torch.isfinite(loss):
                if skip_nonfinite:
                    skipped_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    if verbose:
                        print(f"[anti-crash] non-finite loss: skipped batch at epoch {epoch} (idx {idx})", flush=True)
                    idx += b
                    continue
                raise FloatingPointError(f"non-finite training loss at epoch {epoch} (idx {idx})")

            try:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
            except Exception as exc:  # noqa: BLE001 - OOM during backward/step
                if _is_oom(exc) and auto_fallback and cur_batch_size > min_batch_size:
                    torch.cuda.empty_cache()
                    optimizer.zero_grad(set_to_none=True)
                    old_bs = cur_batch_size
                    cur_batch_size = max(min_batch_size, cur_batch_size // 2)
                    oom_fallbacks += 1
                    if verbose:
                        print(f"[anti-crash] CUDA OOM: batch {old_bs} -> {cur_batch_size}, retrying batch", flush=True)
                    continue
                raise

            steps_run += 1
            seen += b
            idx += b
            acc["loss"] += float(loss.item()) * b
            for k, pv in parts.items():
                acc[k] = acc.get(k, 0.0) + float(pv.item()) * b
            if verbose and progress_every > 0:
                now = time.time()
                if now - last_progress >= progress_every:
                    last_progress = now
                    elapsed = now - ep_step_t0
                    sps = seen / max(elapsed, 1e-9)
                    eta = (n_anchors - seen) / max(sps, 1e-9)
                    print(
                        f"[ep {epoch}/{epochs}] train {seen / max(n_anchors, 1) * 100:5.1f}% "
                        f"| {seen:,}/{n_anchors:,} samples | batch {steps_run} "
                        f"| loss {acc['loss'] / max(seen, 1):.4f} | {sps:,.0f} samp/s "
                        f"| elapsed {_fmt_duration(elapsed)} | eta {_fmt_duration(eta)}",
                        flush=True,
                    )
        seen_n = max(seen, 1)
        tr_loss = acc["loss"] / seen_n
        tr_parts = {k: v / seen_n for k, v in acc.items() if k != "loss"}

        while True:
            try:
                va = evaluate_dataset(
                    model, ds, "val", cfg, n_samples=n_eval, seed=seed + 101,
                    batch_size=cur_eval_bs, verbose=False,
                    progress_every_seconds=progress_every if verbose else 0.0,
                    progress_label=f"ep {epoch}/{epochs} val",
                )
                break
            except Exception as exc:  # noqa: BLE001 - handle validation OOM gracefully
                if _is_oom(exc) and auto_fallback and cur_eval_bs > min_batch_size:
                    torch.cuda.empty_cache()
                    old_bs = cur_eval_bs
                    cur_eval_bs = max(min_batch_size, cur_eval_bs // 2)
                    oom_fallbacks += 1
                    if verbose:
                        print(f"[anti-crash] CUDA OOM in validation: batch {old_bs} -> {cur_eval_bs}, retrying", flush=True)
                    continue
                raise
        va_loss = float(va["loss"])
        improved = va_loss < best_val_loss - 1e-5
        if improved:
            best_val_loss = va_loss
            best_epoch = epoch
            best_val_metrics = va
            bad_epochs = 0
            save_checkpoint(best_path, model=model, cfg=cfg, ds=ds, epoch=epoch, val_metrics=va)
        else:
            bad_epochs += 1
        save_checkpoint(last_path, model=model, cfg=cfg, ds=ds, epoch=epoch, val_metrics=va)

        ov = va.get("overall", {})
        dm = va.get("direction", {})
        vparts = va.get("loss_parts", {})
        tm = va.get("trade", {})
        pol = tm.get("policy", {})
        rec = {
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": tr_loss,
            "train_pinball": tr_parts.get("pinball"),
            "train_direction_ce": tr_parts.get("direction_ce"),
            "train_trade_ce": tr_parts.get("trade_ce"),
            "train_trade_level": tr_parts.get("trade_level"),
            "val_loss": va_loss,
            "val_pinball": ov.get("pinball"),
            "val_pinball_skill_vs_zero": ov.get("pinball_skill_vs_zero"),
            "val_pinball_skill_vs_clim": ov.get("pinball_skill_vs_clim"),
            "val_rmse": ov.get("median_rmse"),
            "val_mae": ov.get("median_mae"),
            "val_coverage": ov.get("coverage"),
            "val_dir_acc": dm.get("accuracy"),
            "val_dir_bacc": dm.get("balanced_accuracy"),
            "val_dir_macro_f1": dm.get("macro_f1"),
            "val_dir_roc_auc": dm.get("roc_auc"),
            "val_trade_ce": vparts.get("trade_ce"),
            "val_trade_level": vparts.get("trade_level"),
            "val_trade_long_acc": tm.get("LONG", {}).get("accuracy_3class"),
            "val_trade_long_acc_resolved": tm.get("LONG", {}).get("accuracy_resolved"),
            "val_trade_short_acc": tm.get("SHORT", {}).get("accuracy_3class"),
            "val_trade_short_acc_resolved": tm.get("SHORT", {}).get("accuracy_resolved"),
            "val_trade_policy_trades": pol.get("n_trades"),
            "val_trade_policy_win_rate": pol.get("win_rate"),
            "val_trade_policy_avg_net_bps": pol.get("avg_net_bps_per_trade"),
            "gate_max_share": va.get("gate", {}).get("max_share"),
            "gate_entropy": va.get("gate", {}).get("entropy"),
            "steps": int(steps_run),
            "seconds": time.time() - ep_t0,
            "improved": bool(improved),
        }
        history.append(rec)
        with open(metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if verbose:
            print(
                f"{epoch:3d} {lr_now:9.2e} {tr_loss:8.4f} {va_loss:8.4f} "
                f"{_f(rec.get('val_dir_acc')):7.4f} {_f(rec.get('val_dir_roc_auc')):7.4f} "
                f"{int(steps_run):>6} {rec['seconds']:6.1f}"
                + (" *" if improved else ""),
                flush=True,
            )
        if epoch >= min_epochs and patience > 0 and bad_epochs >= patience:
            if verbose:
                print(f"[early-stop] no val improvement for {patience} epochs (best epoch {best_epoch})", flush=True)
            break

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    summary = {
        "task": "MTF train/validation (click-run pipeline)",
        "pair": ds.pair,
        "pairs": list(ds.pairs),
        "n_pairs": len(ds.pairs),
        "anchor": ds.anchor,
        "timeframes": list(ds.timeframes),
        "model": "MultiTimeframeTransformer",
        "model_features": {
            "pair_embeddings": int(getattr(model, "n_pairs", 1)),
            "session_features": bool(getattr(model, "use_session", False)),
        },
        "trade_head": bool(tset["enabled"]),
        "trade_settings": tset,
        "training_settings": training_settings(cfg),
        "n_params": count_parameters(model),
        "split_anchor_counts": {k: int(v.numel()) for k, v in ds.split_anchors.items()},
        "non_overlap_stride": int(getattr(ds, "non_overlap_stride", 1)),
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_val_metrics,
        "history": history,
        "anti_crash": {
            "batch_size_start": int(batch_size),
            "batch_size_final": int(cur_batch_size),
            "eval_batch_size_final": int(cur_eval_bs),
            "oom_fallbacks": int(oom_fallbacks),
            "skipped_nonfinite_batches": int(skipped_batches),
        },
        "seconds": time.time() - t_start,
        "paths": {
            "run_dir": str(run_dir),
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(last_path),
            "history_csv": str(run_dir / "history.csv"),
            "metrics_jsonl": str(metrics_jsonl),
            "config_yaml": str(run_dir / "config.yaml"),
        },
        "notes": "Metrics on random-without-replacement subsets of chronological splits; no test data used here.",
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"\n[train] done in {summary['seconds']:.1f}s | best epoch {best_epoch} | best val loss {best_val_loss:.4f}")
        print(f"[saved] {best_path}")
        print(f"[saved] {run_dir / 'summary.json'}")
    return summary
