"""Unit tests for cleaning, ingestion helpers and point-in-time synchronization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: F401,E402
import pandas as pd  # noqa: E402

from fxtrade.data.cleaning import clean_ohlcv, validate_ohlcv  # noqa: E402
from fxtrade.data.synchronization import (  # noqa: E402
    align_asof,
    bar_close_times,
    decision_times,
    synchronize_timeframes,
)


def _bar(ts: str, price: float, interval_min: float = 1.0) -> dict:
    return {
        "timestamp": pd.Timestamp(ts),
        "open": price,
        "high": price + 0.001,
        "low": price - 0.001,
        "close": price + 0.0005,
        "volume": 100.0,
    }


class TestCleaning(unittest.TestCase):
    def test_clean_removes_dups_repairs_ohlc_and_reports(self):
        rows = [
            _bar("2026-01-05 10:00", 1.1000),
            _bar("2026-01-05 10:01", 1.1005),
            _bar("2026-01-05 10:01", 1.1006),          # duplicate -> keep last
            {"timestamp": "2026-01-05 10:02", "open": 1.1, "high": 1.099, "low": 1.101, "close": 1.1002, "volume": 5},
            {"timestamp": "2026-01-05 10:03", "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0, "volume": 5},
            {"timestamp": None, "open": 1.1, "high": 1.1, "low": 1.1, "close": 1.1, "volume": 5},
        ]
        df = pd.DataFrame(rows)
        out, rep = clean_ohlcv(df, pair="eurusd", interval="1m")
        self.assertEqual(rep.pair, "EURUSD")
        self.assertEqual(rep.rows_in, 6)
        self.assertEqual(rep.duplicate_timestamps, 1)
        self.assertEqual(rep.nonpositive_price_dropped, 1)
        self.assertEqual(rep.na_timestamp_dropped, 1)
        self.assertEqual(rep.invalid_ohlc_repaired, 1)
        self.assertEqual(rep.rows_out, 3)
        self.assertEqual(list(out.columns), ["timestamp", "open", "high", "low", "close", "volume"])
        issues = validate_ohlcv(out)
        self.assertTrue(all(v == 0 for v in issues.values()), issues)
        # duplicate kept the later value
        self.assertAlmostEqual(float(out.loc[out["timestamp"] == pd.Timestamp("2026-01-05 10:01"), "open"].iloc[0]), 1.1006)
        # high/low repaired around body
        r = out.iloc[2]
        self.assertGreaterEqual(r["high"], max(r["open"], r["close"]))
        self.assertLessEqual(r["low"], min(r["open"], r["close"]))
        self.assertEqual(rep.gaps, 0)

    def test_clean_normalises_timezone(self):
        df = pd.DataFrame([_bar("2026-01-05 10:00", 1.1)]).assign(
            timestamp=lambda d: pd.to_datetime(d["timestamp"], utc=True).dt.tz_convert("America/New_York")
        )
        out, rep = clean_ohlcv(df, pair="EURUSD", interval="1m")
        self.assertEqual(rep.rows_out, 1)
        self.assertEqual(out["timestamp"].iloc[0], pd.Timestamp("2026-01-05 10:00"))
        self.assertIsNone(out["timestamp"].dt.tz)

    def test_clean_counts_extreme_move(self):
        rows = [_bar("2026-01-05 10:00", 1.0), _bar("2026-01-05 10:01", 1.5)]
        out, rep = clean_ohlcv(pd.DataFrame(rows), pair="EURUSD", interval="1m", max_abs_log_return=0.2)
        self.assertEqual(rep.extreme_return_rows, 1)
        self.assertEqual(rep.rows_out, 2)  # kept by default
        self.assertGreater(rep.max_abs_log_return, 0.2)


class TestSynchronization(unittest.TestCase):
    def test_bar_close_and_decision_times(self):
        ts = pd.DatetimeIndex(["2026-01-05 10:00", "2026-01-05 10:01"])
        close = bar_close_times(ts, "1m")
        self.assertEqual(close[0], pd.Timestamp("2026-01-05 10:01"))
        dec = decision_times(ts, "1m")
        self.assertTrue((dec == close).all())

    def test_asof_uses_only_completed_bars(self):
        # 5m bars: 09:50 (closes 09:55), 09:55 (closes 10:00), 10:00 (closes 10:05)
        f5 = pd.DataFrame([
            _bar("2026-01-05 09:50", 1.1000, 5),
            _bar("2026-01-05 09:55", 1.1010, 5),
            _bar("2026-01-05 10:00", 1.1020, 5),
        ])
        # 1m anchor bars 10:00..10:04 -> decisions 10:01..10:05
        anchor = pd.DataFrame([_bar(f"2026-01-05 10:0{i}", 1.1 + 0.0001 * i, 1) for i in range(5)])
        tau = decision_times(anchor["timestamp"], "1m")
        al = align_asof(f5, "5m", tau, prefix="5m")
        # decision 10:01: 10:00 bar closes 10:05 -> NOT available; use 09:55 bar
        self.assertEqual(al.loc[0, "ts_5m"], pd.Timestamp("2026-01-05 09:55"))
        self.assertAlmostEqual(float(al.loc[0, "open"]), 1.1010)
        self.assertEqual(float(al.loc[0, "age_sec_5m"]), 60.0)
        # decision 10:04 -> still 09:55 bar, age 240s
        self.assertEqual(al.loc[3, "ts_5m"], pd.Timestamp("2026-01-05 09:55"))
        self.assertEqual(float(al.loc[3, "age_sec_5m"]), 240.0)
        # decision 10:05 -> 10:00 bar closes exactly at 10:05 -> available, age 0
        self.assertEqual(al.loc[4, "ts_5m"], pd.Timestamp("2026-01-05 10:00"))
        self.assertEqual(float(al.loc[4, "age_sec_5m"]), 0.0)

    def test_synchronize_handles_weekend_gap(self):
        # 1h bars Friday 21:00 (close 22:00) then Monday 00:00 (close 01:00)
        f1h = pd.DataFrame([_bar("2026-01-09 21:00", 1.10), _bar("2026-01-12 00:00", 1.11)])
        # anchor 1h bars Friday 21:00, Monday 00:00, Monday 01:00
        anchor = pd.DataFrame([_bar("2026-01-09 21:00", 1.1), _bar("2026-01-12 00:00", 1.1), _bar("2026-01-12 01:00", 1.1)])
        panel = synchronize_timeframes(anchor, "1h", {"1h": f1h, "1d": f1h}, intervals={"1h": "1h", "1d": "4h"})
        self.assertEqual(panel.rows, 3)
        # first decision Friday 22:00 has no completed prior 4h bar -> missing
        self.assertTrue(pd.isna(panel.frames["1d"].loc[0, "ts_1d"]))
        self.assertEqual(panel.missing_counts()["1d"], 1)
        # Third anchor is Monday 01:00 -> decision Monday 02:00; the latest 4h
        # bucket is still Friday 21:00 (closes Sat 01:00), age = 49 hours.
        self.assertEqual(panel.frames["1d"].loc[2, "ts_1d"], pd.Timestamp("2026-01-09 21:00"))
        self.assertEqual(float(panel.frames["1d"].loc[2, "age_sec_1d"]), 49 * 3600.0)
        # decision Monday 01:00 for 1h anchor uses Monday 00:00 bar (close 01:00)
        self.assertEqual(panel.frames["1h"].loc[2, "ts_1h"], pd.Timestamp("2026-01-12 00:00"))


if __name__ == "__main__":
    unittest.main()
