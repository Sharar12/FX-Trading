"""Download Dukascopy FX OHLC history with the local `dukascopy-node` CLI.

Data flow: dukascopy-node (Node.js, installed in tools\\dukascopy-node) writes CSV
into a project-local temp folder; this script converts it to parquet with the
same schema as the Yahoo loader (timestamp, open, high, low, close, volume):

    data/raw/dukascopy/<interval>/<PAIR>.parquet
    data/raw/dukascopy/<interval>/manifest.json

Everything stays on D: (Node's npm cache -> .cache\\npm, dukascopy-node cache ->
.cache\\dukascopy, temp -> .cache\\tmp).

Examples:
    python scripts\\download_dukascopy.py --interval 1h
    python scripts\\download_dukascopy.py --interval 1h --from 2005-01-01 --force
    python scripts\\download_dukascopy.py --interval 1d --price-type ask --force
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401  (project-local cache env)
from fxtrade.config import load_config  # noqa: E402
from fxtrade.data.paths import raw_dir  # noqa: E402

NODE_CLI = ROOT / "tools" / "dukascopy-node" / "node_modules" / "dukascopy-node" / "dist" / "cli" / "index.js"

# project interval name -> dukascopy-node timeframe
INTERVAL_TO_TF = {
    "1s": "s1",
    "1m": "m1",
    "5m": "m5",
    "15m": "m15",
    "30m": "m30",
    "1h": "h1",
    "4h": "h4",
    "1d": "d1",
}
FREQ = {"1s": "1s", "1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "4h": "4h", "1d": "1D"}

# project pair -> dukascopy instrument id (add more from https://www.dukascopy-node.app/instruments)
INSTRUMENTS = {
    "EURUSD": "eurusd",
    "GBPUSD": "gbpusd",
    "USDJPY": "usdjpy",
    "AUDUSD": "audusd",
    "USDCHF": "usdchf",
    "USDCAD": "usdcad",
    "NZDUSD": "nzdusd",
    "EURGBP": "eurgbp",
}


def find_node() -> str:
    node = shutil.which("node")
    if not node:
        raise RuntimeError(
            "Node.js not found on PATH. Install Node.js 20+ on D: (e.g. D:\\Apps\\Node.js) and retry."
        )
    return node


def check_cli() -> None:
    if not NODE_CLI.exists():
        raise RuntimeError(
            f"dukascopy-node CLI not found at {NODE_CLI}.\n"
            "Install it once (cache stays in the project):\n"
            "  npm install --prefix tools\\dukascopy-node dukascopy-node --cache .cache\\npm"
        )


def _sub_env() -> dict:
    env = os.environ.copy()
    env["TMP"] = env["TEMP"] = str(ROOT / ".cache" / "tmp")
    env["npm_config_cache"] = str(ROOT / ".cache" / "npm")
    return env


def run_cli(instrument: str, tf: str, from_date: str, to_date: str, price_type: str,
            csv_dir: Path, stem: str, cache_dir: Path) -> Path:
    csv_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_node(),
        str(NODE_CLI),
        "-i", instrument,
        "-from", from_date,
        "-to", to_date,
        "-t", tf,
        "-p", price_type,
        "-f", "csv",
        "-v",                              # include volume column
        "-dir", str(csv_dir),
        "-fn", stem,
        "--cache", "--cache-path", str(cache_dir),
        "--retries", "3",
        "--no-fail-after-retries",       # weekends/holidays can be empty at fine timeframes
        "--rate-limit-retries", "5",
        "--batch-size", "10",
        "--batch-pause", "1000",
    ]
    print(f"  [dukascopy-node] {instrument} {tf} {price_type} {from_date} -> {to_date}")
    result = subprocess.run(cmd, cwd=str(ROOT), env=_sub_env(), capture_output=True, text=True)
    if result.returncode != 0:
        tail = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-25:])
        raise RuntimeError(f"dukascopy-node failed for {instrument} (exit {result.returncode}):\n{tail}")
    csv_path = csv_dir / f"{stem}.csv"
    if not csv_path.exists():
        tail = "\n".join((result.stdout + "\n" + result.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"dukascopy-node produced no CSV for {instrument}:\n{tail}")
    return csv_path


def csv_to_frame(csv_path: Path, interval: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    expected = {"timestamp", "open", "high", "low", "close"}
    if not expected.issubset(df.columns):
        raise ValueError(f"unexpected CSV columns {list(df.columns)} in {csv_path}")
    # dukascopy-node outputs epoch milliseconds in UTC.
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_convert(None)
    df["timestamp"] = df["timestamp"].dt.floor(FREQ[interval])
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"no rows parsed from {csv_path}")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError(f"non-positive prices in {csv_path}")
    return df


def download_pair(pair: str, interval: str, from_date: str, to_date: str, price_type: str,
                  out_dir: Path, cache_dir: Path, force: bool, keep_csv: bool) -> dict:
    out_path = out_dir / f"{pair}.parquet"
    if out_path.exists() and not force:
        existing = pd.read_parquet(out_path, columns=["timestamp"])
        print(f"[skip] {pair}: {out_path.name} exists ({len(existing)} bars) - use --force to refresh")
        return {"pair": pair, "file": str(out_path), "rows": int(len(existing)), "skipped": True}

    instrument = INSTRUMENTS.get(pair, pair.lower())
    tf = INTERVAL_TO_TF[interval]
    stem = f"{pair.lower()}-{interval}-{price_type}-{from_date}-{to_date}".replace(":", "")
    csv_dir = out_dir / ".csv"
    t0 = time.time()
    csv_path = run_cli(instrument, tf, from_date, to_date, price_type, csv_dir, stem, cache_dir)
    df = csv_to_frame(csv_path, interval)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    if not keep_csv:
        csv_path.unlink(missing_ok=True)
    meta = {
        "pair": pair,
        "instrument": instrument,
        "interval": interval,
        "timeframe": tf,
        "price_type": price_type,
        "from": from_date,
        "to": to_date,
        "rows": int(len(df)),
        "start_utc": str(df["timestamp"].iloc[0]),
        "end_utc": str(df["timestamp"].iloc[-1]),
        "file": str(out_path),
        "source": "dukascopy-node 1.52.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.time() - t0, 1),
    }
    print(
        f"[ok]   {pair}: {len(df):7d} bars  {meta['start_utc']} .. {meta['end_utc']}  "
        f"({time.time() - t0:.1f}s)"
    )
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--pairs", nargs="*", default=None, help="e.g. EURUSD GBPUSD (default: from config)")
    parser.add_argument("--interval", choices=sorted(INTERVAL_TO_TF), default="1h")
    parser.add_argument("--from", dest="from_date", default=None, help="inclusive start date YYYY-MM-DD")
    parser.add_argument("--to", dest="to_date", default=None, help="exclusive end date YYYY-MM-DD (default: tomorrow UTC)")
    parser.add_argument("--price-type", choices=["bid", "ask"], default=None)
    parser.add_argument("--force", action="store_true", help="re-download even if parquet exists")
    parser.add_argument("--keep-csv", action="store_true", help="keep the raw CSV next to the parquet")
    args = parser.parse_args(argv)

    check_cli()
    cfg = load_config(args.config)
    pairs = [p.upper() for p in (args.pairs or cfg.data.pairs)]
    unknown = [p for p in pairs if p not in INSTRUMENTS]
    if unknown:
        raise SystemExit(
            f"No Dukascopy instrument mapping for {unknown}. Add it to INSTRUMENTS in scripts\\download_dukascopy.py "
            "(ids: https://www.dukascopy-node.app/instruments)."
        )

    from_date = args.from_date or str(cfg.data.download.get("dukascopy_start", "2015-01-01"))
    to_date = args.to_date
    if not to_date:
        configured_end = cfg.data.download.get("dukascopy_end")
        to_date = str(configured_end) if configured_end else (
            datetime.now(timezone.utc).date() + timedelta(days=1)
        ).isoformat()
    price_type = args.price_type or str(cfg.data.download.get("dukascopy_price_type", "bid"))

    out_dir = raw_dir(cfg, args.interval, source="dukascopy")
    cache_dir = ROOT / ".cache" / "dukascopy"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[dukascopy] pairs={pairs} interval={args.interval} price={price_type} "
          f"range={from_date} .. {to_date} (exclusive) -> {out_dir}")

    manifest_path = out_dir / "manifest.json"
    manifest: dict = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}
    entries: dict = manifest.get("pairs", {})

    t0 = time.time()
    for pair in pairs:
        meta = download_pair(
            pair, args.interval, from_date, to_date, price_type, out_dir, cache_dir, args.force, args.keep_csv
        )
        if not meta.get("skipped"):
            entries[pair] = meta
            # Persist after each pair so an interrupted run keeps its manifest.
            manifest = {
                "source": "dukascopy-node",
                "interval": args.interval,
                "price_type": price_type,
                "pairs": entries,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if not entries and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if entries:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    csv_dir = out_dir / ".csv"
    if csv_dir.exists() and not any(csv_dir.iterdir()):
        csv_dir.rmdir()
    print(f"[dukascopy] done in {time.time() - t0:.1f}s; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
