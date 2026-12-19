"""Build derived candle intervals from Dukascopy base streams (1s / 1m / 1h).

    base stream 1s -> 5s, 10s, 30s
    base stream 1m -> 1m (native), 5m, 10m, 15m, 30m
    base stream 1h -> 1h (native), 4h, 1d

Aggregation is plain OHLCV resampling on UTC-epoch-aligned buckets:
open=first, high=max, low=min, close=last, volume=sum.  Empty buckets are
dropped (no synthetic flat candles).  Output schema matches everything else:
timestamp, open, high, low, close, volume.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..env import local_path

# The 11 forecast resolutions requested by the research design.
FORECAST_INTERVALS = ["5s", "10s", "30s", "1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"]

# Which downloaded base stream each resolution is built from.
BASE_STREAM = {
    "5s": "1s",
    "10s": "1s",
    "30s": "1s",
    "1m": "1m",
    "5m": "1m",
    "10m": "1m",
    "15m": "1m",
    "30m": "1m",
    "1h": "1h",
    "4h": "1h",
    "1d": "1h",
}

# pandas resample rule per project interval.
RESAMPLE_RULE = {
    "5s": "5s",
    "10s": "10s",
    "30s": "30s",
    "1m": "1min",
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
}

BASE_FREQ = {"1s": "1s", "1m": "1min", "1h": "1h"}

DERIVED_INTERVALS = [i for i in FORECAST_INTERVALS if BASE_STREAM[i] != i]


def raw_source_dir(interval: str) -> Path:
    return local_path("data", "raw", "dukascopy", interval)


def resample_ohlcv(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Resample a base OHLCV frame (timestamp, open, high, low, close, volume) to `interval`."""
    rule = RESAMPLE_RULE[interval]
    s = df.set_index("timestamp").sort_index()
    agg = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    out = s.resample(rule, label="left", closed="left", origin="epoch").agg(agg)
    out = out.dropna(subset=["close"]).reset_index()
    out["volume"] = out["volume"].fillna(0.0)
    out = out[["timestamp", "open", "high", "low", "close", "volume"]]
    return out


def build_interval(interval: str, pairs: list[str], force: bool = False) -> dict:
    """Materialise data/raw/dukascopy/<interval>/<PAIR>.parquet for a derived interval."""
    if interval not in BASE_STREAM:
        raise ValueError(f"unknown interval {interval}; expected one of {FORECAST_INTERVALS}")
    base = BASE_STREAM[interval]
    src_dir = raw_source_dir(base)
    dst_dir = raw_source_dir(interval)
    dst_dir.mkdir(parents=True, exist_ok=True)
    entries: dict = {}
    manifest_path = dst_dir / "manifest.json"
    if manifest_path.exists():
        try:
            entries = json.loads(manifest_path.read_text(encoding="utf-8")).get("pairs", {})
        except Exception:
            entries = {}

    for pair in pairs:
        pair = pair.upper()
        src = src_dir / f"{pair}.parquet"
        dst = dst_dir / f"{pair}.parquet"
        if interval == base:
            continue
        if not src.exists():
            print(f"[skip] {interval}: missing base {base} file {src}")
            continue
        if dst.exists() and not force:
            n = len(pd.read_parquet(dst, columns=["timestamp"]))
            print(f"[skip] {interval}/{pair}: exists ({n} bars) - use --force to rebuild")
            meta = entries.get(pair)
            if meta:
                continue
        t0 = time.time()
        base_df = pd.read_parquet(src)
        out = resample_ohlcv(base_df, interval)
        if len(out) == 0:
            print(f"[warn] {interval}/{pair}: no bars after resampling")
            continue
        out.to_parquet(dst, index=False)
        meta = {
            "pair": pair,
            "interval": interval,
            "base_stream": base,
            "rule": RESAMPLE_RULE[interval],
            "rows": int(len(out)),
            "start_utc": str(out["timestamp"].iloc[0]),
            "end_utc": str(out["timestamp"].iloc[-1]),
            "file": str(dst),
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "seconds": round(time.time() - t0, 2),
        }
        entries[pair] = meta
        print(
            f"[ok]   {interval:>3s} <- {base:>2s}  {pair}: {len(out):8d} bars  "
            f"{meta['start_utc']} .. {meta['end_utc']}  ({time.time() - t0:.1f}s)"
        )

    if entries:
        manifest_path.write_text(
            json.dumps({"source": "dukascopy aggregated", "interval": interval, "pairs": entries}, indent=2),
            encoding="utf-8",
        )
    return entries


def build_all(pairs: list[str], intervals: list[str], force: bool = False) -> None:
    for interval in intervals:
        if interval not in BASE_STREAM:
            print(f"[skip] {interval}: not a forecast interval")
            continue
        if BASE_STREAM[interval] == interval:
            print(f"[info] {interval}: base stream, nothing to aggregate")
            continue
        print(f"\n=== building {interval} from {BASE_STREAM[interval]} ===")
        build_interval(interval, pairs, force=force)
