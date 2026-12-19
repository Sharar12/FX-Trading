"""Diagnostic plots for multi-horizon forecasting runs (host-side rendering)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_training(history: list[dict], out_path: Path, title: str = "") -> None:
    plt = _mpl()
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("Huber loss (bps)")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["val_rmse_bps"], label="model RMSE")
    axes[1].plot(df["epoch"], df["val_rmse_zero_bps"], label="zero-forecast RMSE", linestyle="--")
    axes[1].set_title("Validation RMSE per step (bps)")
    axes[1].legend()

    axes[2].plot(df["epoch"], df["val_dir_acc"], label="step dir. accuracy")
    ax2 = axes[2].twinx()
    ax2.plot(df["epoch"], df["val_skill"], label="skill vs zero", color="tab:red", alpha=0.7)
    axes[2].set_title("Validation direction accuracy / skill")
    axes[2].legend(loc="upper left")
    ax2.legend(loc="lower right")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(title or "Training curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_step_metrics(pred: np.ndarray, y: np.ndarray, out_path: Path, title: str = "") -> None:
    """pred, y: (N, H) arrays of per-step returns in bps."""
    plt = _mpl()
    steps = np.arange(1, pred.shape[1] + 1)
    err = pred - y
    rmse = np.sqrt(np.mean(err**2, axis=0))
    rmse_zero = np.sqrt(np.mean(y**2, axis=0))
    nz = y != 0
    dir_ok = ((np.sign(pred) == np.sign(y)) & nz).sum(axis=0) / np.maximum(nz.sum(axis=0), 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].plot(steps, rmse, label="model")
    axes[0].plot(steps, rmse_zero, label="zero forecast", linestyle="--")
    axes[0].set_title("RMSE by forecast step (bps)")
    axes[0].set_xlabel("future candle")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(steps, dir_ok, color="tab:green")
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    axes[1].set_title("Directional accuracy by forecast step")
    axes[1].set_xlabel("future candle")
    axes[1].set_ylim(min(0.45, float(dir_ok.min()) - 0.02), max(0.55, float(dir_ok.max()) + 0.02))
    axes[1].grid(alpha=0.3)
    fig.suptitle(title or "Per-step forecast quality")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_block_equity(
    strategy_net: np.ndarray,
    buy_hold: np.ndarray,
    k: int,
    out_path: Path,
    title: str = "",
    cost_bps: float = 0.0,
) -> None:
    """Cumulative equity over non-overlapping blocks of k bars (arrays of per-block returns)."""
    plt = _mpl()
    eq = np.cumprod(1.0 + strategy_net)
    bh = np.cumprod(1.0 + buy_hold)
    x = np.arange(1, len(eq) + 1) * k
    fig, ax = plt.subplots(1, 1, figsize=(12, 4.5))
    ax.plot(x, eq, label=f"strategy (net, {cost_bps:g} bps/trade leg)", color="tab:blue")
    ax.plot(x, bh, label="buy & hold over same blocks", color="tab:gray", alpha=0.7)
    ax.axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("test bar")
    ax.set_ylabel("growth of 1")
    ax.set_title(title or f"Non-overlapping {k}-bar block strategy")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
