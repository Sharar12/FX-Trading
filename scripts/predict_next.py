r"""Predict the next H candles (default 100) with a trained forecast checkpoint.

Loads a `best.pt` produced by scripts\train_forecast.py, rebuilt features from the
latest raw data on the GPU, and prints/saves the predicted path:

    .\.venv\Scripts\python.exe scripts\predict_next.py ^
        --checkpoint artifacts\forecast_transformer_1h\best.pt

Outputs (next to the checkpoint unless --out is given):
    next_100.csv             step, timestamp_utc, pred_ret_bps, pred_cum_ret_bps, pred_close
    next_100_candles.png     predicted close path after the last observed candle
"""

from __future__ import annotations

import argparse
import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from fxtrade.config import Config  # noqa: E402
from fxtrade.data.dataset import OHLC_COLS, load_aligned_panel  # noqa: E402
from fxtrade.env import assert_cuda, require_cuda  # noqa: E402
from fxtrade.features import FeatureBuilder  # noqa: E402
from fxtrade.forecast.models import build_forecast_model  # noqa: E402

STEP_DELTA = {
    "5s": timedelta(seconds=5),
    "10s": timedelta(seconds=10),
    "30s": timedelta(seconds=30),
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "10m": timedelta(minutes=10),
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


@torch.no_grad()
def predict_from_checkpoint(ckpt_path: Path, out_dir: Path | None = None,
                            csv_name: str = "next_100.csv") -> pd.DataFrame:
    device = require_cuda()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(ckpt["config"])
    if str(cfg.model.name).lower() in ("lstm", "gru"):
        torch.backends.cudnn.enabled = False

    pairs, idx, aligned = load_aligned_panel(cfg)
    target = cfg.data.target_pair.upper()
    T, P = len(idx), len(pairs)
    ohlc = np.empty((T, P, 4), dtype=np.float64)
    for p, pair in enumerate(pairs):
        ohlc[:, p, :] = aligned[pair][OHLC_COLS].to_numpy(dtype=np.float64)
    ohlc_gpu = torch.from_numpy(ohlc).to(device)
    ts_np = idx.to_numpy(dtype="datetime64[s]").astype("int64")
    ts_gpu = torch.from_numpy(ts_np).to(device=device, dtype=torch.int64)

    builder = FeatureBuilder(pairs, target).to(device)
    X_raw = builder(ohlc_gpu, ts_gpu)
    names = list(builder.feature_names)
    saved_names = list(ckpt["feature_names"])
    if names != saved_names:
        raise ValueError(f"feature layout changed since training ({len(names)} vs {len(saved_names)})")

    mean = ckpt["norm_mean"].to(device)
    std = ckpt["norm_std"].to(device)
    X = ((X_raw - mean) / std).clamp(-8.0, 8.0).to(torch.float32).contiguous()

    window = int(ckpt["window"])
    horizon = int(ckpt["horizon"])
    if T < window:
        raise ValueError(f"only {T} bars available; need at least window={window}")

    model = build_forecast_model(cfg, len(names), horizon).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    xb = assert_cuda(X[-window:].unsqueeze(0), "xb")            # (1, W, F)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bool(cfg.train.amp)):
        pred = model(xb)
    pred_bps = pred.float().squeeze(0).double().cpu().numpy()    # (H,)

    delta = STEP_DELTA.get(str(cfg.data.interval), None)
    if delta is None:
        raise ValueError(f"unknown interval {cfg.data.interval}")
    last_ts = pd.Timestamp(idx[-1])
    last_close = float(aligned[target]["close"].iloc[-1])
    cum_bps = np.cumsum(pred_bps)
    path = last_close * np.exp(cum_bps / 1e4)
    out = pd.DataFrame(
        {
            "step": np.arange(1, horizon + 1),
            "timestamp_utc": [(last_ts + delta * (j + 1)).strftime("%Y-%m-%d %H:%M:%S") for j in range(horizon)],
            "pred_ret_bps": pred_bps,
            "pred_cum_ret_bps": cum_bps,
            "pred_close": path,
        }
    )

    out_dir = out_dir or ckpt_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / csv_name
    out.to_csv(csv_path, index=False)

    # ---- simple path plot (host-side rendering only) ------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist_n = min(60, T)
    hist_ts = list(idx[-hist_n:])
    fig, ax = plt.subplots(1, 1, figsize=(13, 4.5))
    ax.plot(range(hist_n), aligned[target]["close"].iloc[-hist_n:].to_numpy(), color="black", label="observed close")
    fut_x = np.arange(hist_n, hist_n + horizon)
    ax.plot(fut_x, path, color="tab:blue", label=f"forecast next {horizon} candles")
    ax.axvline(hist_n - 0.5, color="gray", linestyle="--", linewidth=0.8)
    ticks = np.linspace(0, hist_n + horizon - 1, 6).astype(int)
    labels = [str(hist_ts[t])[5:16] if t < hist_n else str(last_ts + delta * (t - hist_n + 1))[5:16] for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_title(f"{target} {cfg.data.interval} | {cfg.model.name} | forecast from {last_ts} UTC")
    ax.set_ylabel("close")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    png_path = (out_dir / csv_name).with_suffix(".png")
    fig.savefig(png_path, dpi=150)
    plt.close(fig)

    print(f"[predict] {target} {cfg.data.interval} | {cfg.model.name} | last close={last_close:.5f} @ {last_ts} UTC")
    print(f"[predict] next {horizon} candles: predicted cumulative return "
          f"{cum_bps[-1]:+.2f} bps -> {path[-1]:.5f}  (min {path.min():.5f}, max {path.max():.5f})")
    print(out.head(3).to_string(index=False))
    print("...")
    print(out.tail(3).to_string(index=False))
    print(f"[saved] {csv_path}")
    print(f"[saved] {png_path}")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Predict the next H candles with a trained forecast checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="path to best.pt")
    parser.add_argument("--out-dir", default=None, help="where to write next_100.csv / png (default: checkpoint dir)")
    parser.add_argument("--csv-name", default="next_100.csv")
    args = parser.parse_args(argv)
    predict_from_checkpoint(Path(args.checkpoint), Path(args.out_dir) if args.out_dir else None, args.csv_name)


if __name__ == "__main__":
    main()
