"""Reproducible ingestion of project raw market data with provenance metadata.

Raw files live under ``data/raw/<source>/<interval>/<PAIR>.parquet``.  This
module only handles host-side I/O (reading parquet, provenance); all numerical
feature work stays on the GPU in ``fxtrade.features`` and ``fxtrade.mtf``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..env import local_path
from .cleaning import CleaningReport, clean_ohlcv

SUPPORTED_SOURCES = ("dukascopy", "yahoo")
MTF_TIMEFRAMES = ("1m", "5m", "15m", "1h", "4h", "1d")


@dataclass
class LoadedMarket:
    """Cleaned OHLCV frame plus provenance / audit metadata."""

    pair: str
    interval: str
    source: str
    df: pd.DataFrame
    report: CleaningReport
    path: str
    sha256: str
    manifest: dict = field(default_factory=dict)

    @property
    def rows(self) -> int:
        return int(len(self.df))

    def meta(self) -> dict:
        return {
            "pair": self.pair,
            "interval": self.interval,
            "source": self.source,
            "path": self.path,
            "sha256": self.sha256,
            "rows": self.rows,
            "cleaning": self.report.to_dict(),
            "manifest": self.manifest,
        }


def raw_market_path(pair: str, interval: str, source: str = "dukascopy") -> Path:
    src = str(source).lower()
    if src not in SUPPORTED_SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SUPPORTED_SOURCES}")
    return local_path("data", "raw", src, str(interval), f"{pair.upper()}.parquet")


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _read_manifest(directory: Path) -> dict:
    p = directory / "manifest.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def load_market(
    pair: str,
    interval: str,
    source: str = "dukascopy",
    *,
    clean: bool = True,
    max_abs_log_return: float = 0.20,
    drop_extreme_returns: bool = False,
    compute_hash: bool = True,
) -> LoadedMarket:
    """Read one raw parquet file, clean it, and attach source provenance."""
    pair = pair.upper()
    path = raw_market_path(pair, interval, source)
    if not path.exists():
        raise FileNotFoundError(
            f"raw data missing: {path}. Download it first (scripts/download_dukascopy.py "
            f"--interval {interval}) or build derived bars (scripts/build_bars.py)."
        )
    raw = pd.read_parquet(path)
    manifest = _read_manifest(path.parent)
    pair_meta = {}
    if isinstance(manifest.get("pairs"), dict):
        pair_meta = manifest["pairs"].get(pair, {})
    digest = file_sha256(path) if compute_hash else ""

    if clean:
        df, report = clean_ohlcv(
            raw,
            pair=pair,
            interval=interval,
            max_abs_log_return=max_abs_log_return,
            drop_extreme_returns=drop_extreme_returns,
        )
    else:
        df = raw.copy()
        report = CleaningReport(pair=pair, interval=interval, rows_in=len(raw), rows_out=len(raw))

    return LoadedMarket(
        pair=pair,
        interval=interval,
        source=str(source).lower(),
        df=df,
        report=report,
        path=str(path),
        sha256=digest,
        manifest={"file_meta": pair_meta, "source_manifest": {k: v for k, v in manifest.items() if k != "pairs"}},
    )


def available_intervals(pair: str, source: str = "dukascopy") -> list[str]:
    """Intervals that have a raw parquet file for ``pair``."""
    root = local_path("data", "raw", str(source).lower())
    if not root.exists():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / f"{pair.upper()}.parquet").exists():
            out.append(d.name)
    return out
