"""Build script: aggregate Dukascopy base streams into all forecast intervals.

    python scripts\\build_bars.py                    # all derived intervals
    python scripts\\build_bars.py --intervals 5m 10m 4h 1d --force
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401
from fxtrade.config import load_config  # noqa: E402
from fxtrade.forecast.bars import DERIVED_INTERVALS, build_all  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "forecast_default.yaml"))
    parser.add_argument("--intervals", nargs="*", default=DERIVED_INTERVALS)
    parser.add_argument("--pairs", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    pairs = [p.upper() for p in (args.pairs or cfg.data.pairs)]
    build_all(pairs, args.intervals, force=args.force)


if __name__ == "__main__":
    main()
