r"""Print a coverage table of downloaded/derived raw parquet files.

    python scripts\inspect_data.py            # both sources, all intervals
    python scripts\inspect_data.py --source dukascopy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401

import pandas as pd  # noqa: E402

from fxtrade.env import local_path  # noqa: E402

ORDER = ["5s", "10s", "30s", "1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["dukascopy", "yahoo", "all"], default="all")
    args = parser.parse_args()
    sources = ["dukascopy", "yahoo"] if args.source == "all" else [args.source]
    for source in sources:
        print(f"\n=== {source} (data/raw/{source}) ===")
        rows = []
        for iv in ORDER:
            d = local_path("data", "raw", source, iv)
            if not d.exists():
                continue
            for f in sorted(d.glob("*.parquet")):
                df = pd.read_parquet(f, columns=["timestamp"])
                size_mb = f.stat().st_size / 1e6
                rows.append(
                    {
                        "interval": iv,
                        "pair": f.stem,
                        "rows": len(df),
                        "start_utc": str(df["timestamp"].min()),
                        "end_utc": str(df["timestamp"].max()),
                        "MB": round(size_mb, 1),
                    }
                )
        if not rows:
            print("  (no parquet files)")
            continue
        out = pd.DataFrame(rows)
        out["_i"] = out["interval"].map(lambda x: ORDER.index(x) if x in ORDER else 99)
        out = out.sort_values(["_i", "pair"]).drop(columns="_i")
        print(out.to_string(index=False))


if __name__ == "__main__":
    main()
