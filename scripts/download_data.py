"""Download the FX panel used by the experiments (Yahoo Finance -> data/raw/yahoo)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxtrade.data.download import main  # noqa: E402

if __name__ == "__main__":
    main()
