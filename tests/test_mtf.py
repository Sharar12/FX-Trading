"""Unit + integration tests for the multi-timeframe GPU stores/dataset."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: F401,E402
import torch  # noqa: E402

from fxtrade.env import require_cuda  # noqa: E402
from fxtrade.mtf import load_mtf_config, prepare_mtf_dataset  # noqa: E402
from fxtrade.mtf.store import MultiTimeframeStore, TimeframeStore  # noqa: E402


def _synthetic_store(name: str, T: int = 20, F: int = 2, step: int = 60, avail_lag: int = 60):
    dev = require_cuda()
    X = torch.arange(T * F, device=dev, dtype=torch.float32).reshape(T, F)
    bar_ts = torch.arange(T, device=dev, dtype=torch.long) * step
    avail = bar_ts + avail_lag
    return TimeframeStore(
        name=name,
        pair="TEST",
        source="synthetic",
        X=X,
        bar_ts=bar_ts,
        avail=avail,
        feature_names=[f"f{i}" for i in range(F)],
        norm_mean=torch.zeros(F, device=dev),
        norm_std=torch.ones(F, device=dev),
        norm_rows=T,
    )


class TestTimeframeStore(unittest.TestCase):
    def test_asof_and_padding(self):
        s = _synthetic_store("1m", T=20, F=2)
        tau = torch.tensor([0, 59, 60, 61, 119, 120, 1000], device=s.avail.device)
        idx = s.asof_indices(tau)
        self.assertEqual(idx.tolist(), [-1, -1, 0, 0, 0, 1, 15])

        # End-index mode with known nonnegative bar indices.
        anchor = torch.tensor([0, 1, 5], device=s.avail.device)
        w = s.gather_windows(anchor, lookback=3)
        self.assertEqual(tuple(w.shape), (3, 3, 2))
        # window ending at bar 0: left-padded with bar 0
        self.assertTrue(torch.equal(w[0, 0], s.X[0]) and torch.equal(w[0, 2], s.X[0]))
        # window ending at bar 1: [bar0, bar0, bar1]
        self.assertTrue(torch.equal(w[1, 0], s.X[0]) and torch.equal(w[1, 1], s.X[0]) and torch.equal(w[1, 2], s.X[1]))
        # full window ending at bar 5 -> rows 3,4,5
        self.assertTrue(torch.equal(w[2], s.X[3:6]))

        # As-of mode resolves each tau through avail <= tau.
        w2 = s.gather_windows(torch.zeros(2, dtype=torch.long, device=s.avail.device), lookback=2,
                              tau_epoch=torch.tensor([120, 180], device=s.avail.device))
        self.assertTrue(torch.equal(w2[0, -1], s.X[1]))  # tau=120 -> row 1 closes at 120
        self.assertTrue(torch.equal(w2[1, -1], s.X[2]))  # tau=180 -> row 2 closes at 180

    def test_multitf_valid_mask_and_gather(self):
        a = _synthetic_store("1m", T=20, F=2, step=60, avail_lag=60)
        b = _synthetic_store("5m", T=10, F=3, step=300, avail_lag=300)
        ms = MultiTimeframeStore(pair="TEST", anchor="1m", timeframes={"1m": a, "5m": b}, lookbacks={"1m": 3, "5m": 2})
        # earliest valid decision: max(1m avail[2]=180, 5m avail[1]=600) = 600
        self.assertEqual(ms.earliest_valid_epoch(), 600)
        anchor_idx = torch.tensor([0, 1, 8, 9, 10, 15], device=a.avail.device)
        mask = ms.valid_anchor_mask(anchor_idx)
        # decision = (i+1)*60 : valid when >= 600 -> i >= 9 (indices 9, 10, 15)
        self.assertEqual(mask.tolist(), [False, False, False, True, True, True])
        windows, asof, tau = ms.gather_sample(anchor_idx[4:])
        self.assertEqual(tuple(windows["1m"].shape), (2, 3, 2))
        self.assertEqual(tuple(windows["5m"].shape), (2, 2, 3))
        # point-in-time: selected bar closes <= decision and the next one closes after
        for tf, s in ms.timeframes.items():
            self.assertTrue((s.avail[asof[tf]] <= tau).all())
            nxt = asof[tf] + 1
            ok = nxt < s.rows
            self.assertTrue((s.avail[nxt[ok]] > tau[ok]).all())
        # anchor resolves to the anchor bar itself (decision at its close)
        self.assertTrue(torch.equal(asof["1m"], anchor_idx[4:]))


class TestPrepareMTFIntegration(unittest.TestCase):
    def test_prepare_on_real_1h_4h_1d(self):
        from fxtrade.data.ingestion import raw_market_path

        for iv in ("1h", "4h", "1d"):
            if not raw_market_path("EURUSD", iv, "dukascopy").exists():
                self.skipTest(f"EURUSD {iv} raw parquet not available")
        overrides = [
            "mtf.timeframes=[1h, 4h, 1d]",
            "mtf.anchor=1h",
            "mtf.lookbacks.1h=64",
            "mtf.lookbacks.4h=32",
            "mtf.lookbacks.1d=16",
            "mtf.embargo_days=2",
        ]
        cfg = load_mtf_config(overrides=overrides)
        ds = prepare_mtf_dataset(cfg, pair="EURUSD", verbose=False)
        self.assertEqual(ds.timeframes, ["1h", "4h", "1d"])
        self.assertEqual(ds.anchor, "1h")
        for split in ("train", "val", "test"):
            self.assertGreater(int(ds.split_anchors[split].numel()), 100)
        for tf, s in ds.store.timeframes.items():
            self.assertEqual(s.n_features, 11)
            self.assertEqual(tuple(s.X.shape), (s.rows, 11))
            self.assertTrue(torch.isfinite(s.X).all())
            self.assertTrue(bool((s.avail[1:] > s.avail[:-1]).all()))
            # training-only normalisation rows
            expected_rows = int((s.avail <= ds.train_end_tau).sum().item())
            self.assertEqual(s.norm_rows, expected_rows)
            self.assertLess(s.norm_rows, s.rows)
            # normalised training slice is centred/scaled (clipping at +-8 is negligible)
            tr = s.X[: s.norm_rows].to(torch.float64)
            self.assertLess(float(tr.mean().abs().item()), 0.02)
            self.assertLess(float((tr.std(unbiased=False) - 1.0).abs().item()), 0.05)

        # chronological ordering with embargo between splits
        tau = ds.decision_tau
        tr = ds.split_anchors["train"]
        va = ds.split_anchors["val"]
        te = ds.split_anchors["test"]
        self.assertLess(int(tr.max().item()), int(va.min().item()))
        self.assertLess(int(va.max().item()), int(te.min().item()))
        self.assertGreaterEqual(int(tau[va[0]].item()), int(tau[tr[-1]].item()) + ds.embargo_sec)
        self.assertGreaterEqual(int(tau[te[0]].item()), int(tau[va[-1]].item()) + ds.embargo_sec)

        # real batch check incl. point-in-time invariants
        b = ds.get_batch("val", 8, torch.Generator(device=tau.device).manual_seed(0))
        for tf, w in b["windows"].items():
            s = ds.store.timeframes[tf]
            self.assertEqual(tuple(w.shape), (8, ds.lookbacks[tf], 11))
            self.assertTrue(torch.isfinite(w).all())
            self.assertTrue((s.avail[b["asof"][tf]] <= b["tau"]).all())
            nxt = b["asof"][tf] + 1
            ok = nxt < s.rows
            self.assertTrue((s.avail[nxt[ok]] > b["tau"][ok]).all())
            # window ends at the as-of bar
            self.assertTrue(torch.equal(w[:, -1, :], s.X[b["asof"][tf]]))
        self.assertTrue(torch.equal(b["asof"]["1h"], b["anchor_idx"]))
        summary = ds.summary()
        self.assertEqual(summary["pair"], "EURUSD")
        self.assertIn("train", summary["samples_per_split"])


if __name__ == "__main__":
    unittest.main()
