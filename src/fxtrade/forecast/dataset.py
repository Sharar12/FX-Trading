"""GPU dataset for multi-horizon candle forecasting.

For every sample (window ending at bar t) the target is the vector of the next H
per-bar log returns in basis points:

    Y[t, j] = 1e4 * log(close[t + 1 + j] / close[t + j]),   j = 0 .. H-1

Summing the first k targets gives the log return from close[t] to close[t+k],
so the same target tensor serves per-step and cumulative-path evaluation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..data.dataset import OHLC_COLS, _iso, load_aligned_panel
from ..env import require_cuda
from ..features import FeatureBuilder


@dataclass
class ForecastData:
    X: torch.Tensor                       # (T, F) normalised features, float32, CUDA
    Y: torch.Tensor                       # (T, H) next-H log returns in bps, float32, CUDA
    timestamps: torch.Tensor              # (T,) UTC epoch seconds, int64, CUDA
    feature_names: list[str]
    norm_mean: torch.Tensor               # (F,) CUDA
    norm_std: torch.Tensor                # (F,) CUDA
    window: int
    horizon: int
    target_pair: str
    interval: str
    source: str
    split_ranges: dict[str, tuple[int, int]]
    split_indices: dict[str, torch.Tensor]
    bars_per_year: dict[str, float]
    segment_info: dict[str, dict] = field(default_factory=dict)
    raw_rows: int = 0

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def summary(self) -> dict:
        return {
            "target_pair": self.target_pair,
            "interval": self.interval,
            "source": self.source,
            "rows": int(self.X.shape[0]),
            "n_features": self.n_features,
            "window": self.window,
            "horizon": self.horizon,
            "samples_per_split": {k: int(v.numel()) for k, v in self.split_indices.items()},
            "split_ranges": {k: list(v) for k, v in self.split_ranges.items()},
            "segments": self.segment_info,
            "bars_per_year": self.bars_per_year,
            "feature_names": self.feature_names,
        }


def prepare_forecast_dataset(cfg, verbose: bool = True) -> ForecastData:
    """Load raw interval parquet, featurise and window entirely on the GPU."""
    t0 = time.time()
    device = require_cuda()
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
    X_raw = builder(ohlc_gpu, ts_gpu)  # (T, F) float32 GPU
    del ohlc_gpu, ohlc
    feature_names = list(builder.feature_names)

    window = int(cfg.data.window)
    horizon = int(cfg.data.horizon)
    if horizon < 1:
        raise ValueError("data.horizon must be >= 1")

    # ---- split row ranges with purge/embargo gap ---------------------------
    fr = cfg.data.splits
    tr_f, va_f, te_f = float(fr["train"]), float(fr["val"]), float(fr["test"])
    if abs(tr_f + va_f + te_f - 1.0) > 1e-6:
        raise ValueError(f"data.splits must sum to 1, got {tr_f}+{va_f}+{te_f}")
    a = int(T * tr_f)
    b = int(T * (tr_f + va_f))
    gap = window + horizon + int(cfg.data.get("gap_bars", 0))
    segments = {"train": (0, a), "val": (a + gap, b), "test": (b + gap, T)}
    for name, (lo, hi) in segments.items():
        if hi - lo <= window + horizon + 4:
            raise ValueError(
                f"split '{name}' too short ({hi - lo} rows) for window={window}, horizon={horizon}. "
                "Use more data, smaller window/horizon, or adjust splits."
            )

    # ---- normalisation from training rows only -----------------------------
    X_train = X_raw[:a]
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    X = ((X_raw - mean) / std).clamp(-8.0, 8.0).to(torch.float32).contiguous()

    # ---- targets: next H per-bar log returns in bps ------------------------
    close_np = aligned[target]["close"].to_numpy(dtype=np.float64)
    logc = torch.log(torch.from_numpy(close_np.copy()).to(device=device, dtype=torch.float64))
    fwd = logc[1:] - logc[:-1]                       # (T-1,) log return from i to i+1
    Y = torch.zeros((T, horizon), dtype=torch.float32, device=device)
    n_valid = T - horizon
    if n_valid <= 0:
        raise ValueError("not enough rows for the requested horizon")
    Y[:n_valid] = fwd.unfold(0, horizon, 1).to(torch.float32) * 1e4

    # ---- valid window start indices per split ------------------------------
    split_indices: dict[str, torch.Tensor] = {}
    for name, (lo, hi) in segments.items():
        cand = torch.arange(lo + window - 1, hi - horizon, device=device, dtype=torch.long)
        if cand.numel() == 0:
            raise ValueError(f"split '{name}' has no valid samples")
        split_indices[name] = cand.contiguous()

    bars_per_year: dict[str, float] = {}
    for name, (lo, hi) in segments.items():
        span_years = float(ts_np[hi - 1] - ts_np[lo]) / (365.25 * 86400.0)
        bars_per_year[name] = float((hi - lo) / span_years) if span_years > 0 else 0.0

    segment_info: dict[str, dict] = {}
    for name, (lo, hi) in segments.items():
        sub = split_indices[name]
        ysub = Y[sub]
        segment_info[name] = {
            "row_range": [int(lo), int(hi)],
            "rows": int(hi - lo),
            "start_utc": _iso(ts_np[lo]),
            "end_utc": _iso(ts_np[hi - 1]),
            "samples": int(sub.numel()),
            "bars_per_year": bars_per_year[name],
            "first_sample_utc": _iso(ts_np[int(sub[0])]),
            "last_sample_utc": _iso(ts_np[int(sub[-1])]),
            "step_std_bps": float(ysub.std().item()) if ysub.numel() > 1 else 0.0,
        }

    data = ForecastData(
        X=X,
        Y=Y,
        timestamps=ts_gpu,
        feature_names=feature_names,
        norm_mean=mean.to(torch.float32).contiguous(),
        norm_std=std.to(torch.float32).contiguous(),
        window=window,
        horizon=horizon,
        target_pair=target,
        interval=str(cfg.data.interval),
        source=str(cfg.data.get("source", "yahoo")),
        split_ranges=segments,
        split_indices=split_indices,
        bars_per_year=bars_per_year,
        segment_info=segment_info,
        raw_rows=T,
    )
    if verbose:
        print(
            f"[data] {target} {data.interval} ({data.source}): {T} rows x {len(pairs)} pairs, "
            f"{data.n_features} features, window={window}, forecast horizon={horizon} bars "
            f"({time.time() - t0:.1f}s)"
        )
        for name, info in segment_info.items():
            print(
                f"       {name:5s}: {info['samples']:7d} samples  "
                f"{info['first_sample_utc']} .. {info['last_sample_utc']}  "
                f"step_std={info['step_std_bps']:.2f} bps  bars/yr={info['bars_per_year']:.0f}"
            )
    return data


def gather_windows(X: torch.Tensor, idx: torch.Tensor, window: int) -> torch.Tensor:
    """Gather (B, W, F) windows ending at sample indices `idx` (GPU only)."""
    pos = idx - (window - 1)
    w = X.unfold(0, window, 1)[pos]
    return w.transpose(1, 2).contiguous()
