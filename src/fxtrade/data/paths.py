"""Resolve project-local raw data directories for each data source."""

from __future__ import annotations

from pathlib import Path

from ..env import local_path

SOURCES = ("yahoo", "dukascopy")


def raw_root(cfg, source: str | None = None) -> Path:
    """Root folder for a source, e.g. data/raw/dukascopy (or data.raw_dir if set)."""
    src = str(source or cfg.data.get("source", "yahoo")).lower()
    raw = cfg.data.get("raw_dir")
    if raw:
        return local_path(raw)
    return local_path("data", "raw", src)


def raw_dir(cfg, interval: str | None = None, source: str | None = None) -> Path:
    return raw_root(cfg, source) / str(interval or cfg.data.interval)


def raw_file(cfg, pair: str, interval: str | None = None, source: str | None = None) -> Path:
    return raw_dir(cfg, interval, source) / f"{pair.upper()}.parquet"
