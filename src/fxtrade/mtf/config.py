"""Config helper for the multi-timeframe research pipeline."""

from __future__ import annotations

from pathlib import Path

from ..config import Config, load_config
from ..env import ROOT

DEFAULT_PATH = ROOT / "configs" / "mtf_default.yaml"


def load_mtf_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load an MTF experiment config merged over ``configs/mtf_default.yaml``."""
    target = Path(path) if path is not None else DEFAULT_PATH
    return load_config(target, overrides=overrides, base_path=DEFAULT_PATH)
