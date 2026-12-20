"""Validation and cleaning for raw OHLCV candle frames (Phase 1/2).

Every raw parquet file is passed through :func:`clean_ohlcv` before it reaches
feature engineering.  The function never silently changes the meaning of the
data; it repairs impossible OHLC orderings (``high`` below a traded price) and
records every action in a :class:`CleaningReport` that is persisted in the
prepared-data manifest.

Conventions
-----------
* Timestamps are UTC and stored as tz-naive ``datetime64[ns]`` (same as the
  existing pipeline); a timezone-aware input is converted to UTC first.
* Output columns: ``timestamp, open, high, low, close, volume`` (float64 OHLCV).
* Rows are sorted ascending by timestamp with the last duplicate kept.
* Genuine large price moves are *not* deleted by default (FX flash moves are
  real).  They are counted in the report when ``|log return|`` exceeds
  ``max_abs_log_return`` so the researcher can review them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close"]

INTERVAL_MINUTES = {
    "5s": 5 / 60,
    "10s": 10 / 60,
    "30s": 0.5,
    "1m": 1.0,
    "5m": 5.0,
    "10m": 10.0,
    "15m": 15.0,
    "30m": 30.0,
    "1h": 60.0,
    "4h": 240.0,
    "1d": 1440.0,
}


@dataclass
class CleaningReport:
    """Audit trail of one raw-candle cleaning pass."""

    pair: str
    interval: str
    rows_in: int = 0
    rows_out: int = 0
    na_timestamp_dropped: int = 0
    na_price_dropped: int = 0
    duplicate_timestamps: int = 0
    nonpositive_price_dropped: int = 0
    invalid_ohlc_repaired: int = 0
    zero_range_rows: int = 0
    extreme_return_rows: int = 0
    max_abs_log_return: float = 0.0
    gaps: int = 0
    largest_gap_hours: float = 0.0
    first_utc: str = ""
    last_utc: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _normalise_timestamps(raw: pd.Series) -> pd.Series:
    """Parse to UTC and drop the timezone (tz-naive UTC, project convention)."""
    ts = pd.to_datetime(raw, utc=True, errors="coerce")
    return ts.dt.tz_convert("UTC").dt.tz_localize(None)


def clean_ohlcv(
    df: pd.DataFrame,
    pair: str = "",
    interval: str = "",
    *,
    max_abs_log_return: float = 0.20,
    drop_extreme_returns: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Validate, de-duplicate, repair and sort one OHLCV frame.

    Parameters
    ----------
    df:
        Raw frame containing at least ``timestamp, open, high, low, close``;
        ``volume`` is optional and filled with zeros when absent.
    max_abs_log_return:
        Threshold above which a one-bar close-to-close log move is counted as
        extreme in the report (0.20 = 20%, deliberately generous for FX).
    drop_extreme_returns:
        If True, extreme-return rows are dropped instead of only reported.
        Default False: genuine FX dislocations should remain in the sample.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"OHLCV frame is missing required columns {missing}; got {list(df.columns)}")

    rep = CleaningReport(pair=pair.upper(), interval=interval, rows_in=int(len(df)))
    out = df.copy()

    if "volume" not in out.columns:
        out["volume"] = 0.0
        rep.notes.append("volume column absent; filled with zeros (spot FX has no consolidated volume)")

    ts = _normalise_timestamps(out["timestamp"])
    bad_ts = ts.isna()
    rep.na_timestamp_dropped = int(bad_ts.sum())
    out = out.loc[~bad_ts].copy()
    out["timestamp"] = ts.loc[~bad_ts].to_numpy()

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")

    bad_price = out[["open", "high", "low", "close"]].isna().any(axis=1)
    rep.na_price_dropped = int(bad_price.sum())
    out = out.loc[~bad_price].copy()
    out["volume"] = out["volume"].fillna(0.0).clip(lower=0.0)

    # Stable sort, then keep the last occurrence of each timestamp.
    out = out.sort_values("timestamp", kind="mergesort")
    dup = out.duplicated("timestamp", keep="last")
    rep.duplicate_timestamps = int(dup.sum())
    out = out.loc[~dup].copy()

    nonpos = (out[["open", "high", "low", "close"]] <= 0.0).any(axis=1)
    rep.nonpositive_price_dropped = int(nonpos.sum())
    out = out.loc[~nonpos].copy()

    if out.empty:
        rep.notes.append("frame is empty after cleaning")
        return out.reset_index(drop=True)[OHLCV_COLUMNS], rep

    o, h, l, c = (out[k].to_numpy() for k in ("open", "high", "low", "close"))
    hi_fixed = np.maximum.reduce([h, o, l, c])
    lo_fixed = np.minimum.reduce([l, o, h, c])
    bad_hl = (hi_fixed != h) | (lo_fixed != l)
    rep.invalid_ohlc_repaired = int(bad_hl.sum())
    out["high"] = hi_fixed
    out["low"] = lo_fixed

    out = out[OHLCV_COLUMNS].reset_index(drop=True)
    rep.zero_range_rows = int((out["high"] == out["low"]).sum())

    logc = np.log(out["close"].to_numpy(dtype=np.float64))
    r = np.diff(logc)
    if r.size:
        abs_r = np.abs(r)
        extreme = np.zeros(len(out), dtype=bool)
        extreme[1:] = abs_r > float(max_abs_log_return)
        rep.extreme_return_rows = int(extreme.sum())
        rep.max_abs_log_return = float(abs_r.max())
        if drop_extreme_returns and rep.extreme_return_rows:
            out = out.loc[~extreme].reset_index(drop=True)
            rep.notes.append(f"dropped {int(extreme.sum())} rows with |log return| > {max_abs_log_return}")

    if interval in INTERVAL_MINUTES and len(out) > 1:
        step_s = INTERVAL_MINUTES[interval] * 60.0
        dt_s = np.diff(out["timestamp"].to_numpy(dtype="datetime64[s]").astype("int64")).astype(np.float64)
        gap = dt_s > 1.5 * step_s
        rep.gaps = int(gap.sum())
        rep.largest_gap_hours = float(dt_s.max() / 3600.0) if dt_s.size else 0.0

    if len(out):
        rep.first_utc = str(out["timestamp"].iloc[0])
        rep.last_utc = str(out["timestamp"].iloc[-1])
    rep.rows_out = int(len(out))
    return out, rep


def validate_ohlcv(df: pd.DataFrame) -> dict[str, int]:
    """Quick invariant check used by tests and the preparation script."""
    issues = {
        "non_monotonic_timestamps": int((df["timestamp"].diff().dropna() <= pd.Timedelta(0)).sum()),
        "duplicate_timestamps": int(df["timestamp"].duplicated().sum()),
        "nan_rows": int(df[OHLCV_COLUMNS].isna().any(axis=1).sum()),
        "nonpositive_prices": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
        "high_below_body": int((df["high"] < df[["open", "close"]].max(axis=1)).sum()),
        "low_above_body": int((df["low"] > df[["open", "close"]].min(axis=1)).sum()),
        "negative_volume": int((df["volume"] < 0).sum()),
    }
    return issues
