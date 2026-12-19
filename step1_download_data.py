r"""STEP 1 of 3 - click Run in PyCharm: download + prepare all Dukascopy data.

What it does
------------
1. Downloads the three base Dukascopy streams for the focus pairs
   (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD by default):
       * 1s from 2026-11-19  (~30 days for 5s / 10s / 30s)
       * 1m from 2021-01-01  (5 years for 1m / 5m / 15m)
       * 1h from 2003-05-01  (long history for higher timeframes)
   Existing parquet files are skipped, so running this again is fast.
   Add ``--force`` in the PyCharm Run Parameters to re-download everything
   (the first full download takes roughly 30 minutes).
2. Rebuilds the derived candles from the base streams (UTC-aligned OHLCV
   resampling, empty buckets dropped) into data/raw/dukascopy/<interval>/:
       1s -> 5s, 10s, 30s
       1m -> 5m, 10m, 15m, 30m
       1h -> 4h, 1d
3. Checks that every file needed by the five-second TP/SL model
   (5s, 10s, 30s, 1m, 5m, 15m) and the 1m model (1m, 5m, 15m, 1h, 4h, 1d)
   exists for every pair.

After this file finishes, run ``step2_train_validate.py``.

Optional terminal overrides: ``--pairs EURUSD`` or ``--force``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fxtrade.env  # noqa: E402,F401  (project-local caches/temp on D:)

from fxtrade.forecast.bars import build_all  # noqa: E402
from fxtrade.mtf.config import load_mtf_config  # noqa: E402
import download_dukascopy  # noqa: E402

BASE_STREAMS = [("1s", "2026-11-19"), ("1m", "2021-01-01"), ("1h", "2003-05-01")]
DERIVED_INTERVALS = ["5s", "10s", "30s", "5m", "10m", "15m", "30m", "4h", "1d"]
MODEL_TIMEFRAMES_5S = ["5s", "10s", "30s", "1m", "5m", "15m"]
MODEL_TIMEFRAMES_1M = ["1m", "5m", "15m", "1h", "4h", "1d"]
MODEL_TIMEFRAMES = ["5s", "10s", "30s", "1m", "5m", "15m", "1h", "4h", "1d"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="STEP 1: download and build Dukascopy data")
    parser.add_argument("--pairs", nargs="*", default=None, help="default: focus pairs from configs/mtf_default.yaml")
    parser.add_argument("--force", action="store_true", help="re-download base streams even if parquet exists (slow)")
    args = parser.parse_args(argv)

    t0 = time.time()
    cfg = load_mtf_config()
    pairs = [p.upper() for p in (args.pairs or cfg.mtf.pairs)]
    print("=" * 78)
    print("STEP 1/3  DOWNLOAD + PREPARE DATA")
    print(f"pairs      : {', '.join(pairs)}")
    print(f"base       : 1s (from 2026-11-19), 1m (from 2021-01-01), 1h (from 2003-05-01)")
    print(f"derived    : {', '.join(DERIVED_INTERVALS)}")
    print(f"data root  : {ROOT / 'data' / 'raw' / 'dukascopy'}")
    print(f"force      : {bool(args.force)}")
    print("=" * 78, flush=True)

    for interval, from_date in BASE_STREAMS:
        print(f"\n--- base stream {interval} (from {from_date}) ---", flush=True)
        dl_args = ["--interval", interval, "--from", from_date, "--pairs", *pairs]
        if args.force:
            dl_args.append("--force")
        download_dukascopy.main(dl_args)

    print("\n--- rebuild derived candles from base streams ---", flush=True)
    build_all(pairs, DERIVED_INTERVALS, force=True)

    missing = []
    for pair in pairs:
        for iv in MODEL_TIMEFRAMES:
            path = ROOT / "data" / "raw" / "dukascopy" / iv / f"{pair}.parquet"
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise RuntimeError("missing required data files:\n  " + "\n  ".join(missing))

    print("\n" + "=" * 78)
    print(f"STEP 1 COMPLETE in {time.time() - t0:.1f}s")
    print(f"All five-second (5s, 10s, 30s, 1m, 5m, 15m) and 1m (1m, 5m, 15m, 1h, 4h, 1d) "
          f"model data files exist for: {', '.join(pairs)}")
    print("NEXT: open and Run  step2_train_validate.py")
    print("=" * 78)


if __name__ == "__main__":
    main()
