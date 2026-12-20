"""Download free FX OHLC history from Yahoo Finance into local parquet files.

Only I/O runs on the host; network output is written under data/raw/yahoo/ inside
the project folder.  Usage:
    python -m fxtrade.data.download --interval both
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..config import load_config
from ..env import ROOT, local_path
from .paths import raw_dir

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")


def yahoo_symbol(pair: str) -> str:
    pair = pair.upper().replace("/", "")
    return f"{pair}=X"


def fetch_chart(
    symbol: str, interval: str, query: str, retries: int = 5
) -> dict:
    """`query` is the URL query string, e.g. 'range=730d' or 'period1=...&period2=...'."""
    last_err: Exception | None = None
    for attempt in range(retries):
        host = YAHOO_HOSTS[attempt % len(YAHOO_HOSTS)]
        url = f"https://{host}/v8/finance/chart/{symbol}?interval={interval}&{query}&includePrePost=false"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": UA, "Accept": "application/json", "Accept-Language": "en-US,en;q=0.9"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.load(resp)
            result = payload["chart"]["result"]
            if not result:
                raise RuntimeError(f"empty chart result for {symbol}: {payload['chart'].get('error')}")
            return result[0]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, KeyError, RuntimeError) as exc:
            last_err = exc
            wait = 2.0 * (attempt + 1)
            print(f"  retry {attempt + 1}/{retries} for {symbol} {interval}: {exc} (sleep {wait:.1f}s)")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {symbol} {interval} {rng}: {last_err}")


def parse_chart(result: dict, interval: str) -> pd.DataFrame:
    ts = result.get("timestamp") or []
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="s", utc=True).tz_convert(None),
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["close"]).copy()
    for col in ("open", "high", "low"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df["close"])
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    # Snap to the bar boundary so timestamps are regular.
    freq = "1h" if interval.endswith("h") else "1D"
    df["timestamp"] = df["timestamp"].dt.floor(freq)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("non-positive prices in downloaded data")
    return df


def download_pair(pair: str, interval: str, query: str, label: str, out_dir: Path) -> dict:
    symbol = yahoo_symbol(pair)
    print(f"[download] {pair} ({symbol}) interval={interval} {label}")
    result = fetch_chart(symbol, interval, query)
    df = parse_chart(result, interval)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{pair}.parquet"
    df.to_parquet(path, index=False)
    meta = {
        "pair": pair,
        "symbol": symbol,
        "interval": interval,
        "query": query,
        "rows": int(len(df)),
        "start_utc": str(df["timestamp"].iloc[0]),
        "end_utc": str(df["timestamp"].iloc[-1]),
        "file": str(path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    print(f"           -> {len(df):6d} bars  {meta['start_utc']} .. {meta['end_utc']}")
    return meta


def download_all(pairs: list[str], intervals: list[str], cfg) -> None:
    for interval in intervals:
        out_dir = raw_dir(cfg, interval, source="yahoo")
        if interval.endswith("h"):
            # Yahoo caps intraday history at 730 days for 1h bars.
            query = f"range={cfg.data.download.hourly_range}"
            label = f"last {cfg.data.download.hourly_range}"
        else:
            # range=max returns *monthly* bars for FX on Yahoo; explicit period
            # bounds return true daily bars.
            start = pd.Timestamp(str(cfg.data.download.daily_start), tz="UTC")
            end = pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=1)
            query = f"period1={int(start.timestamp())}&period2={int(end.timestamp())}"
            label = f"daily since {cfg.data.download.daily_start}"
        manifest = []
        for pair in pairs:
            manifest.append(download_pair(pair, interval, query, label, out_dir))
        with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump({"interval": interval, "query": query, "pairs": manifest}, f, indent=2)
        print(f"[download] manifest saved: {out_dir / 'manifest.json'}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--interval", choices=["1h", "1d", "both"], default="both")
    parser.add_argument("--pairs", nargs="*", default=None, help="override pair list, e.g. EURUSD GBPUSD")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    pairs = [p.upper() for p in (args.pairs or cfg.data.pairs)]
    intervals = ["1h", "1d"] if args.interval == "both" else [args.interval]
    download_all(pairs, intervals, cfg)


if __name__ == "__main__":
    main()
