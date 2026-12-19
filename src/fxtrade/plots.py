"""Publication-style diagnostic plots written next to each run's artifacts.

Plotting is a presentation step performed on the host (matplotlib); all numbers
come from the GPU pipeline and the files stay in the run directory.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_training_curves(history: list[dict], out_path: Path, title: str = "") -> None:
    plt = _mpl()
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(df["epoch"], df["train_loss"], label="train")
    axes[0].plot(df["epoch"], df["val_loss"], label="val")
    axes[0].set_title("BCE loss")
    axes[0].legend()

    axes[1].plot(df["epoch"], df["val_acc"], label="accuracy")
    axes[1].plot(df["epoch"], df["val_bacc"], label="balanced acc")
    axes[1].set_title("Validation accuracy")
    axes[1].legend()

    axes[2].plot(df["epoch"], df["val_auc"], label="ROC AUC", color="tab:green")
    ax2 = axes[2].twinx()
    ax2.plot(df["epoch"], df["val_sharpe"], label="val Sharpe (net)", color="tab:orange", alpha=0.7)
    axes[2].set_title("Validation AUC / strategy Sharpe")
    axes[2].legend(loc="upper left")
    ax2.legend(loc="lower right")

    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.suptitle(title or "Training curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_equity(pred: pd.DataFrame, out_path: Path, title: str = "", cost_bps: float = 0.0) -> None:
    plt = _mpl()
    ts = pd.to_datetime(pred["timestamp"])
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    axes[0].plot(ts, pred["equity"], label=f"strategy equity (net, {cost_bps:g} bps)", color="tab:blue")
    axes[0].plot(ts, pred["buy_hold_equity"], label="frictionless buy & hold", color="tab:gray", alpha=0.7)
    axes[0].axhline(1.0, color="black", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("growth of 1")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_title(title or "Out-of-sample equity curve")

    pos = pred["position"].to_numpy()
    axes[1].fill_between(ts, pos, step="mid", alpha=0.5, color="tab:purple", linewidth=0)
    axes[1].set_ylabel("position")
    axes[1].set_yticks([-1, 0, 1])
    axes[1].set_ylim(-1.2, 1.2)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
