"""Tests for pooled multi-pair dataset, conditional features and clean evaluation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import fxtrade.env  # noqa: F401,E402
import torch  # noqa: E402

from fxtrade.config import Config  # noqa: E402
from fxtrade.env import require_cuda  # noqa: E402
from fxtrade.features import DEFAULT_BLOCKS, extract_timeframe_features  # noqa: E402
from fxtrade.mtf.dataset import MTFDataset, MultiPairMTFDataset  # noqa: E402
from fxtrade.mtf.evaluation import evaluate_dataset  # noqa: E402
from fxtrade.mtf.model import MultiTimeframeTransformer  # noqa: E402
from fxtrade.mtf.store import MultiTimeframeStore, TimeframeStore  # noqa: E402
from step3_test import build_verdict  # noqa: E402


def _pair_dataset(pair: str, seed: int, T: int = 320, lookback: int = 8, horizon: int = 3):
    dev = require_cuda()
    g = torch.Generator(device=dev).manual_seed(seed)
    rets = 0.0004 * torch.randn(T, device=dev, generator=g)
    close = (1.1 + 0.01 * seed) * torch.exp(torch.cumsum(rets, dim=0))
    open_ = torch.cat([close[:1], close[:-1]])
    high = torch.maximum(open_, close) * 1.0006
    low = torch.minimum(open_, close) * 0.9994
    X, names = extract_timeframe_features(open_, high, low, close, blocks=DEFAULT_BLOCKS)
    X = torch.nan_to_num(X, nan=0.0, posinf=8.0, neginf=-8.0).clamp(-8.0, 8.0).to(torch.float32).contiguous()
    bar_ts = torch.arange(T, device=dev, dtype=torch.long) * 60
    avail = bar_ts + 60
    store = TimeframeStore(
        name="1m",
        pair=pair,
        source="synthetic",
        X=X,
        bar_ts=bar_ts,
        avail=avail,
        feature_names=names,
        norm_mean=torch.zeros(len(names), device=dev),
        norm_std=torch.ones(len(names), device=dev),
        norm_rows=T,
        high=high.to(torch.float32),
        low=low.to(torch.float32),
        close=close.to(torch.float32),
    )
    lookbacks = {"1m": lookback}
    horizons = {"1m": [horizon]}
    trade_cfg = {"enabled": False}
    ms = MultiTimeframeStore(pair=pair, anchor="1m", timeframes={"1m": store}, lookbacks=lookbacks)
    splits = {
        "train": torch.arange(lookback - 1, 200, device=dev),
        "val": torch.arange(200, 256, device=dev),
        "test": torch.arange(256, 312, device=dev),
    }
    non_overlap = {k: v[::horizon].contiguous() for k, v in splits.items()}
    split_info = {
        name: {
            "rows": T,
            "anchors": int(sel.numel()),
            "first_decision_utc": f"{name}-first",
            "last_decision_utc": f"{name}-last",
        }
        for name, sel in splits.items()
    }
    return MTFDataset(
        pair=pair,
        anchor="1m",
        source="synthetic",
        store=ms,
        anchor_bar_ts=bar_ts,
        decision_tau=avail,
        train_end_tau=int(avail[199].item()),
        split_ranges={"train": (0, 200), "val": (200, 256), "test": (256, 312)},
        split_anchors=splits,
        embargo_sec=60,
        split_info=split_info,
        seconds=0.0,
        horizons=horizons,
        trade_cfg=trade_cfg,
        non_overlap_anchors=non_overlap,
        non_overlap_stride=horizon,
    )


def _pooled_pair():
    d0 = _pair_dataset("PA", 1)
    d1 = _pair_dataset("PB", 2)
    return MultiPairMTFDataset([d0, d1]), d0, d1


class TestMultiPairDataset(unittest.TestCase):
    def test_pooled_anchors_batches_and_non_overlap_subset(self):
        dev = require_cuda()
        ds, d0, d1 = _pooled_pair()
        self.assertEqual(ds.pairs, ["PA", "PB"])
        self.assertEqual(ds.anchor, "1m")
        self.assertEqual(ds.lookbacks, {"1m": 8})
        for split in ("train", "val", "test"):
            self.assertEqual(
                int(ds.split_anchors[split].numel()),
                int(d0.split_anchors[split].numel()) + int(d1.split_anchors[split].numel()),
            )
            self.assertEqual(
                int(ds.non_overlap_anchors[split].numel()),
                int(d0.non_overlap_anchors[split].numel()) + int(d1.non_overlap_anchors[split].numel()),
            )

        test_anchors = ds.split_anchors["test"]
        n0 = int(d0.split_anchors["test"].numel())
        batch = ds.gather_batch(test_anchors)
        self.assertTrue(bool((batch["pair_id"][:n0] == 0).all()))
        self.assertTrue(bool((batch["pair_id"][n0:] == 1).all()))
        self.assertEqual(tuple(batch["windows"]["1m"].shape), (int(test_anchors.numel()), 8, 73))
        w0, _, tau0 = d0.store.gather_sample(d0.split_anchors["test"])
        self.assertTrue(torch.equal(batch["windows"]["1m"][:n0], w0["1m"]))
        self.assertTrue(torch.equal(batch["tau"][:n0], tau0))
        self.assertEqual(tuple(batch["session"].shape), (int(test_anchors.numel()), 4))
        self.assertTrue(torch.isfinite(batch["session"]).all())
        self.assertEqual(tuple(batch["labels"]["1m"].shape), (int(test_anchors.numel()), 1))

        mask = ds.is_non_overlapping("test", test_anchors)
        expected_no = int(d0.non_overlap_anchors["test"].numel() + d1.non_overlap_anchors["test"].numel())
        self.assertEqual(int(mask.sum().item()), expected_no)
        self.assertTrue(bool(ds.is_non_overlapping("test", ds.non_overlap_anchors["test"]).all()))

        s1 = ds.sample_anchors("test", 16, seed=123)
        s2 = ds.sample_anchors("test", 16, seed=123)
        self.assertTrue(torch.equal(s1, s2))
        self.assertEqual(int(s1.numel()), 16)
        self.assertTrue(bool((s1[1:] > s1[:-1]).all()))
        summ = ds.summary()
        self.assertEqual(summ["pairs"], ["PA", "PB"])
        self.assertEqual(summ["non_overlap_stride"], 3)
        self.assertEqual(summ["samples_per_split"]["test"], int(test_anchors.numel()))
        self.assertTrue((s1.device.type == "cuda") and (dev.type == "cuda"))


class TestPooledEvaluation(unittest.TestCase):
    def _cfg(self):
        return Config({
            "research": {"seed": 7},
            "mtf": {
                "pairs": ["PA", "PB"],
                "anchor": "1m",
                "timeframes": ["1m"],
                "trade": {"enabled": False},
                "train": {
                    "quantiles": [0.1, 0.5, 0.9],
                    "pinball_weight": 0.1,
                    "direction_weight": 3.0,
                    "gate_entropy_weight": 0.01,
                    "direction_include_hold": False,
                    "direction_horizon": 3,
                    "direction_cost_bps": 1.2,
                    "direction_class_weights": [1.0, 1.0],
                    "baseline_samples": 64,
                    "eval_batch_size": 32,
                    "amp": False,
                },
            },
        })

    def test_pooled_evaluation_reports_roc_auc_per_pair_and_non_overlap(self):
        dev = require_cuda()
        ds, _, _ = _pooled_pair()
        cfg = self._cfg()
        model = MultiTimeframeTransformer(
            timeframes=["1m"], lookbacks={"1m": 8}, horizons={"1m": [3]},
            feature_names=ds.feature_names, anchor="1m", d_model=16, n_heads=4,
            n_layers=1, ff_dim=32, dropout=0.0, tokens_per_tf=2, expert_hidden=8,
            trade_head=False, direction_classes=2, n_pairs=2, use_session=True,
        ).to(dev)
        metrics = evaluate_dataset(
            model, ds, "test", cfg, n_samples=500, seed=42, batch_size=32, verbose=False
        )
        self.assertEqual(metrics["dataset"]["pairs"], ["PA", "PB"])
        total_test = int(ds.split_anchors["test"].numel())
        self.assertEqual(metrics["dataset"]["evaluated_anchors"], total_test)
        dm = metrics["direction"]
        self.assertEqual(dm["n"], total_test)
        self.assertIsNotNone(dm["roc_auc"])
        self.assertGreaterEqual(float(dm["roc_auc"]), 0.0)
        self.assertLessEqual(float(dm["roc_auc"]), 1.0)
        self.assertIsNotNone(dm["baseline_prior_roc_auc"])
        self.assertEqual(set(dm["per_pair"]), {"PA", "PB"})
        self.assertEqual(dm["per_pair"]["PA"]["n"], 56)
        self.assertEqual(dm["per_pair"]["PB"]["n"], 56)
        self.assertIn("roc_auc", dm["per_pair"]["PA"])

        no = metrics["non_overlap"]
        expected_no = int(ds.non_overlap_anchors["test"].numel())
        self.assertEqual(no["n_anchors"], expected_no)
        self.assertEqual(no["stride"], 3)
        self.assertEqual(no["direction"]["n"], expected_no)
        self.assertIsNotNone(no["direction"]["roc_auc"])
        self.assertEqual(no["forecast"]["1m"]["pooled"]["n"], expected_no)
        self.assertNotIn("trade", metrics)

        verdict = build_verdict(metrics)
        self.assertEqual(verdict["non_overlap"]["n_anchors"], expected_no)
        self.assertEqual(verdict["non_overlap"]["direction_n"], expected_no)
        self.assertIsNotNone(verdict["direction"]["roc_auc"])
        self.assertGreaterEqual(verdict["direction"]["roc_auc"], 0.0)
        self.assertLessEqual(verdict["direction"]["roc_auc"], 1.0)
        self.assertEqual(len(verdict["lines"]), 5)


if __name__ == "__main__":
    unittest.main()
