"""Build the GPU training tensors from downloaded parquet files.

Host-side work is limited to reading/aligning files.  Feature construction,
normalisation, labelling, windowing and batching all happen on the GPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..env import local_path, require_cuda
from ..features import FeatureBuilder
from .paths import raw_dir, raw_file

OHLC_COLS = ["open", "high", "low", "close"]


def _iso(ts_sec: int) -> str:
    return datetime.fromtimestamp(int(ts_sec), tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


@dataclass
class PreparedData:
    X: torch.Tensor                      # (T, F) normalised features, float32, CUDA
    y: torch.Tensor                      # (T,) binary direction label, float32, CUDA
    fwd_ret: torch.Tensor                # (T,) log return close_t -> close_{t+h}, float32, CUDA
    timestamps: torch.Tensor             # (T,) UTC epoch seconds, int64, CUDA
    feature_names: list[str]
    norm_mean: torch.Tensor              # (F,) CUDA
    norm_std: torch.Tensor               # (F,) CUDA
    window: int
    horizon: int
    target_pair: str
    interval: str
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
            "rows": int(self.X.shape[0]),
            "n_features": self.n_features,
            "window": self.window,
            "horizon": self.horizon,
            "features_per_split": {k: int(v.numel()) for k, v in self.split_indices.items()},
            "split_ranges": {k: list(v) for k, v in self.split_ranges.items()},
            "segments": self.segment_info,
            "bars_per_year": self.bars_per_year,
            "feature_names": self.feature_names,
        }


def load_aligned_panel(cfg) -> tuple[list[str], pd.DatetimeIndex, dict[str, pd.DataFrame]]:
    """Read raw parquet files and align all pairs on the union of timestamps."""
    pairs = [p.upper() for p in cfg.data.pairs]
    target = cfg.data.target_pair.upper()
    if target not in pairs:
        raise ValueError(f"target_pair {target} must be one of data.pairs {pairs}")

    source = str(cfg.data.get("source", "yahoo")).lower()
    missing = [p for p in pairs if not raw_file(cfg, p).exists()]
    if missing:
        script = "download_dukascopy.py" if source == "dukascopy" else "download_data.py"
        raise FileNotFoundError(
            f"missing raw data for {missing} in {raw_dir(cfg)}. "
            f"Run: python scripts\\{script} --interval {cfg.data.interval}"
        )

    full: dict[str, pd.DataFrame] = {}
    union: pd.DatetimeIndex | None = None
    for pair in pairs:
        df = pd.read_parquet(raw_file(cfg, pair))
        df = df.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")
        df = df[OHLC_COLS].astype("float64")
        full[pair] = df
        union = df.index if union is None else union.union(df.index)

    assert union is not None
    union = union.sort_values()
    target_start = full[target].first_valid_index()
    if target_start is None:
        raise ValueError(f"no valid {target} prices found")
    idx = union[union >= target_start]
    if len(idx) < 50:
        raise ValueError(f"alignment produced only {len(idx)} rows")

    aligned: dict[str, pd.DataFrame] = {}
    for pair in pairs:
        d = full[pair].reindex(idx).ffill()
        if pair != target:
            # Leading NaNs (pair starts later) -> stale price; returns become 0 (no future info).
            d = d.bfill().ffill()
        if d.isna().any().any():
            bad = int(d.isna().any(axis=1).sum())
            raise ValueError(f"{pair}: {bad} rows still NaN after alignment")
        aligned[pair] = d
    return pairs, idx, aligned


def prepare_dataset(cfg, verbose: bool = True) -> PreparedData:
    """Load, featurise (GPU), split, normalise (train stats), label and index (GPU)."""
    t0 = time.time()
    device = require_cuda()
    pairs, idx, aligned = load_aligned_panel(cfg)
    target = cfg.data.target_pair.upper()
    T, P = len(idx), len(pairs)

    ohlc = np.empty((T, P, 4), dtype=np.float64)
    for p, pair in enumerate(pairs):
        ohlc[:, p, :] = aligned[pair][OHLC_COLS].to_numpy(dtype=np.float64)
    ohlc_gpu = torch.from_numpy(ohlc).to(device)  # (T, P, 4) float64 on GPU

    ts_np = idx.to_numpy(dtype="datetime64[s]").astype("int64")
    ts_gpu = torch.from_numpy(ts_np).to(device=device, dtype=torch.int64)

    builder = FeatureBuilder(pairs, target).to(device)
    X_raw = builder(ohlc_gpu, ts_gpu)  # (T, F) float32, GPU
    del ohlc_gpu, ohlc
    feature_names = list(builder.feature_names)

    # ---- split row ranges with a purge/embargo gap -------------------------
    window = int(cfg.data.window)
    horizon = int(cfg.data.horizon)
    if horizon < 1:
        raise ValueError("data.horizon must be >= 1")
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
                "Use more data, a smaller window, or adjust splits."
            )

    # ---- normalisation statistics from the training rows only --------------
    X_train = X_raw[:a]
    mean = X_train.mean(dim=0)
    std = X_train.std(dim=0, unbiased=False)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    X = ((X_raw - mean) / std).clamp(-8.0, 8.0).to(torch.float32).contiguous()

    # ---- labels: direction of the next-horizon return ----------------------
    close_np = aligned[target]["close"].to_numpy(dtype=np.float64)
    logc = torch.log(torch.from_numpy(close_np.copy()).to(device=device, dtype=torch.float64))
    fwd = torch.zeros(T, dtype=torch.float64, device=device)
    valid = torch.zeros(T, dtype=torch.bool, device=device)
    fwd[: T - horizon] = logc[horizon:] - logc[: T - horizon]
    valid[: T - horizon] = True
    fwd_ret = fwd.to(torch.float32)
    y = (fwd_ret > 0).to(torch.float32)
    valid = valid & (fwd_ret != 0.0)

    # ---- valid window start indices per split ------------------------------
    split_indices: dict[str, torch.Tensor] = {}
    for name, (lo, hi) in segments.items():
        cand = torch.arange(lo + window - 1, hi - horizon, device=device, dtype=torch.long)
        cand = cand[valid[cand]]
        if cand.numel() == 0:
            raise ValueError(f"split '{name}' has no valid samples")
        split_indices[name] = cand.contiguous()

    bars_per_year: dict[str, float] = {}
    for name, (lo, hi) in segments.items():
        span_years = float((ts_np[hi - 1] - ts_np[lo])) / (365.25 * 86400.0)
        bars_per_year[name] = float((hi - lo) / span_years) if span_years > 0 else 0.0

    segment_info = {}
    for name, (lo, hi) in segments.items():
        sub = split_indices[name]
        segment_info[name] = {
            "row_range": [int(lo), int(hi)],
            "rows": int(hi - lo),
            "start_utc": _iso(ts_np[lo]),
            "end_utc": _iso(ts_np[hi - 1]),
            "samples": int(sub.numel()),
            "bars_per_year": bars_per_year[name],
            "pos_rate": float(y[sub].mean().item()),
            "first_sample_utc": _iso(ts_np[int(sub[0])]),
            "last_sample_utc": _iso(ts_np[int(sub[-1])]),
        }

    data = PreparedData(
        X=X,
        y=y,
        fwd_ret=fwd_ret,
        timestamps=ts_gpu,
        feature_names=feature_names,
        norm_mean=mean.to(torch.float32).contiguous(),
        norm_std=std.to(torch.float32).contiguous(),
        window=window,
        horizon=horizon,
        target_pair=target,
        interval=str(cfg.data.interval),
        split_ranges=segments,
        split_indices=split_indices,
        bars_per_year=bars_per_year,
        segment_info=segment_info,
        raw_rows=T,
    )
    if verbose:
        print(
            f"[data] {target} {cfg.data.interval}: {T} aligned rows x {len(pairs)} pairs, "
            f"{data.n_features} features, window={window}, horizon={horizon} "
            f"({time.time() - t0:.1f}s)"
        )
        for name, info in segment_info.items():
            print(
                f"       {name:5s}: {info['samples']:6d} samples  "
                f"{info['first_sample_utc']} .. {info['last_sample_utc']}  "
                f"pos_rate={info['pos_rate']:.3f}  bars/yr={info['bars_per_year']:.0f}"
            )
    return data


def gather_windows(X: torch.Tensor, idx: torch.Tensor, window: int) -> torch.Tensor:
    """Gather (B, W, F) windows ending at the sample indices `idx` (GPU only)."""
    pos = idx - (window - 1)
    w = X.unfold(0, window, 1)[pos]          # (B, F, W)
    return w.transpose(1, 2).contiguous()    # (B, W, F)
