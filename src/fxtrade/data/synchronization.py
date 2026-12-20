"""Point-in-time multi-timeframe synchronization (Phase 2).

A candle with open timestamp ``t`` and timeframe duration ``D`` is only
*available* once it has closed, i.e. at ``available_at = t + D``.  A decision
made at time ``tau`` may use that candle iff ``available_at <= tau``.  This is
the single rule that prevents future-data leakage across timeframes.

The functions operate on host-side timestamp indices; the gathered numerical
tensors live on the GPU.  Weekend gaps, missing candles and DST changes need no
special-casing because every lookup is an as-of search on actual timestamps:
no synthetic candles are generated and stale higher-timeframe bars are reused
until the next bar closes (their age is recorded in the aligned frame).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Timeframe durations in seconds.  Daily FX bars built from the 1h stream are
# 24h UTC buckets, so a constant duration is exact for our data.
INTERVAL_SECONDS: dict[str, int] = {
    "5s": 5,
    "10s": 10,
    "30s": 30,
    "1m": 60,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def interval_seconds(interval: str) -> int:
    if interval not in INTERVAL_SECONDS:
        raise ValueError(f"unknown interval {interval!r}; expected one of {list(INTERVAL_SECONDS)}")
    return INTERVAL_SECONDS[interval]


def bar_close_times(timestamps: pd.Series | pd.DatetimeIndex, interval: str) -> pd.DatetimeIndex:
    """``available_at`` for candles opened at ``timestamps``."""
    idx = pd.DatetimeIndex(timestamps)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx + pd.to_timedelta(interval_seconds(interval), unit="s")


def decision_times(anchor_timestamps: pd.Series | pd.DatetimeIndex, anchor_interval: str) -> pd.DatetimeIndex:
    """Times at which an anchor candle has just closed and a decision is made."""
    return bar_close_times(anchor_timestamps, anchor_interval)


def align_asof(
    frame: pd.DataFrame,
    interval: str,
    decision_tau: pd.DatetimeIndex,
    *,
    prefix: str = "",
) -> pd.DataFrame:
    """As-of align one timeframe's bars onto ``decision_tau`` (completed bars only).

    Returns a frame with one row per entry of ``decision_tau`` and columns:
    ``ts_<tf or prefix>`` (open timestamp of the selected bar), ``age_sec_*``
    (decision time minus that bar's close time), plus the OHLCV columns.
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        if "timestamp" not in frame.columns:
            raise KeyError("frame needs a 'timestamp' column or a DatetimeIndex")
        f = frame.sort_values("timestamp").reset_index(drop=True)
    else:
        f = frame.sort_index().reset_index()
        if "timestamp" not in f.columns:
            f = f.rename(columns={f.columns[0]: "timestamp"})

    ts = pd.DatetimeIndex(f["timestamp"])
    if ts.tz is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    f = f.assign(timestamp=ts)
    f = f.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp", keep="last")
    avail = bar_close_times(f["timestamp"], interval)

    left = pd.DataFrame({"__tau": pd.DatetimeIndex(decision_tau)})
    left["__row"] = np.arange(len(left), dtype=np.int64)
    right = f.copy()
    right["__avail"] = avail
    # merge_asof matches the last right key <= left key (available_at <= tau).
    merged = pd.merge_asof(
        left.sort_values("__tau"),
        right.sort_values("__avail"),
        left_on="__tau",
        right_on="__avail",
        direction="backward",
        allow_exact_matches=True,
    ).sort_values("__row")

    tag = prefix or interval
    merged = merged.rename(columns={"timestamp": f"ts_{tag}"})
    merged[f"age_sec_{tag}"] = (merged["__tau"] - merged["__avail"]).dt.total_seconds()
    value_cols = [c for c in f.columns if c != "timestamp"]
    return merged[[f"ts_{tag}", f"age_sec_{tag}"] + value_cols].reset_index(drop=True)


@dataclass
class SynchronizedPanel:
    """All timeframes aligned to one anchor timeframe's decision clock."""

    anchor_interval: str
    decision_tau: pd.DatetimeIndex
    frames: dict[str, pd.DataFrame]  # tf -> aligned OHLCV frame (same length as decision_tau)
    lookbacks: dict[str, int] = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return int(len(self.decision_tau))

    def age_summary(self, tf: str) -> dict[str, float]:
        age = self.frames[tf][f"age_sec_{tf}"].to_numpy(dtype=np.float64)
        return {
            "median_sec": float(np.nanmedian(age)),
            "p95_sec": float(np.nanpercentile(age, 95)),
            "max_sec": float(np.nanmax(age)),
        }

    def missing_counts(self) -> dict[str, int]:
        """Number of decision times where no completed bar existed yet for a tf."""
        return {
            tf: int(df[f"ts_{tf}"].isna().sum())
            for tf, df in self.frames.items()
        }


def synchronize_timeframes(
    anchor_frame: pd.DataFrame,
    anchor_interval: str,
    other_frames: dict[str, pd.DataFrame],
    intervals: dict[str, str] | None = None,
    *,
    anchor_timestamps: pd.Series | pd.DatetimeIndex | None = None,
) -> SynchronizedPanel:
    """Synchronize ``other_frames`` to the anchor decision clock.

    Parameters
    ----------
    anchor_frame:
        Bars of the anchor timeframe (needed only if ``anchor_timestamps`` is
        not given).
    anchor_interval:
        Timeframe identifier of the anchor (e.g. ``"1m"`` or ``"1h"``).
    other_frames:
        Mapping ``timeframe -> OHLCV DataFrame`` (may include the anchor).
    intervals:
        Optional explicit interval map (defaults to using the dict keys).
    anchor_timestamps:
        Explicit subset of anchor bar open timestamps (e.g. test period only).
    """
    if anchor_timestamps is None:
        if "timestamp" not in anchor_frame.columns:
            raise KeyError("anchor_frame needs a 'timestamp' column")
        timestamps = pd.Series(pd.to_datetime(anchor_frame["timestamp"]).to_numpy())
    else:
        timestamps = pd.Series(pd.to_datetime(anchor_timestamps).to_numpy())
    tau = decision_times(timestamps, anchor_interval)

    tf_intervals = intervals or {tf: tf for tf in other_frames}
    frames: dict[str, pd.DataFrame] = {}
    for tf, df in other_frames.items():
        iv = tf_intervals[tf]
        frames[tf] = align_asof(df, iv, tau, prefix=tf)
    return SynchronizedPanel(anchor_interval=anchor_interval, decision_tau=tau, frames=frames)
