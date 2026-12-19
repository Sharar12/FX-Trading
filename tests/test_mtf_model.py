"""Unit tests for MTF labels and the multi-timeframe model forward pass."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: F401,E402
import torch  # noqa: E402

from fxtrade.env import require_cuda  # noqa: E402
from fxtrade.features import DEFAULT_BLOCKS, extract_timeframe_features  # noqa: E402
from fxtrade.mtf.labels import BUY, HOLD, SELL, direction_labels, forward_returns_bps  # noqa: E402
from fxtrade.mtf.evaluation import (  # noqa: E402
    _binary_roc_auc,
    _direction_metrics,
    _policy_stats,
    _quantile_stats,
    _trade_metrics,
)
from fxtrade.mtf.model import MultiTimeframeTransformer  # noqa: E402
from fxtrade.mtf.trade import (  # noqa: E402
    LONG,
    SHORT,
    SL,
    TIMEOUT,
    TP,
    trade_settings,
    triple_barrier_outcomes,
)


class TestLabels(unittest.TestCase):
    def test_direction_labels_binary_no_hold(self):
        dev = require_cuda()
        r = torch.tensor([-5.0, -1.2, -0.5, 0.0, 0.9, 1.2, 3.0], device=dev)
        y = direction_labels(r, 1.2, include_hold=False)
        self.assertEqual(y.tolist(), [0, 0, 0, 0, 1, 1, 1])

    def test_forward_returns_and_validity(self):
        dev = require_cuda()
        close = torch.tensor([100.0, 101.0, 102.0, 103.0, 104.0], device=dev)
        asof = torch.tensor([0, 1, 3], device=dev)
        rets, ok = forward_returns_bps(close, asof, [1, 2, 4])
        self.assertEqual(tuple(rets.shape), (3, 3))
        # anchor 0: close[1]/close[0], close[2]/close[0], close[4]/close[0]
        self.assertAlmostEqual(float(rets[0, 0]), 1e4 * torch.log(torch.tensor(101.0 / 100.0)).item(), places=3)
        self.assertAlmostEqual(float(rets[0, 2]), 1e4 * torch.log(torch.tensor(104.0 / 100.0)).item(), places=3)
        # anchor 3 (index 3): h=1 reaches end (idx 4) valid; h=2 and 4 invalid
        self.assertTrue(bool(ok[2, 0]))
        self.assertFalse(bool(ok[2, 1]))
        self.assertFalse(bool(ok[2, 2]))
        # anchor 1: h=4 -> index 5 invalid, h=2 -> index 3 valid (103/101)
        self.assertAlmostEqual(float(rets[1, 1]), 1e4 * torch.log(torch.tensor(103.0 / 101.0)).item(), places=3)
        self.assertFalse(bool(ok[1, 2]))

    def test_direction_labels_cost_dead_zone(self):
        dev = require_cuda()
        r = torch.tensor([-5.0, -1.2, -0.5, 0.0, 0.9, 1.2, 3.0], device=dev)
        y = direction_labels(r, 1.2)
        self.assertEqual(y.tolist(), [SELL, HOLD, HOLD, HOLD, HOLD, HOLD, BUY])


class TestModel(unittest.TestCase):
    def test_forward_shapes_monotone_quantiles_and_gate(self):
        dev = require_cuda()
        T = 300
        g = torch.Generator(device=dev).manual_seed(3)
        c = (1.1 * torch.exp(torch.cumsum(0.0002 * torch.randn(T, device=dev, generator=g), dim=0))).float()
        o = torch.cat([c[:1], c[:-1]])
        h = torch.maximum(o, c) * 1.001
        l = torch.minimum(o, c) * 0.999
        _, names = extract_timeframe_features(o, h, l, c, blocks=DEFAULT_BLOCKS)
        self.assertEqual(len(names), 73)

        tfs = ["1m", "5m", "15m", "1h", "4h", "1d"]
        lookbacks = {"1m": 64, "5m": 64, "15m": 64, "1h": 64, "4h": 64, "1d": 64}
        horizons = {tf: [1, 3, 6, 12, 24] for tf in tfs}
        model = MultiTimeframeTransformer(
            timeframes=tfs, lookbacks=lookbacks, horizons=horizons, feature_names=names,
            anchor="1m", d_model=32, n_heads=4, n_layers=1, ff_dim=64, dropout=0.0,
            tokens_per_tf=8, expert_hidden=16,
        ).to(dev)
        self.assertTrue(all(p.device.type == "cuda" for p in model.parameters()))
        self.assertEqual(model.n_experts, 7)

        B = 3
        windows = {tf: 0.1 * torch.randn(B, 64, 73, device=dev, generator=g) for tf in tfs}
        out = model(windows)
        self.assertEqual(set(out["quantiles"]), set(tfs))
        for tf in tfs:
            q = out["quantiles"][tf]
            self.assertEqual(tuple(q.shape), (B, 5, 3))
            self.assertTrue(torch.isfinite(q).all())
            self.assertTrue(bool((q[..., 0] <= q[..., 1]).all() and (q[..., 1] <= q[..., 2]).all()))
        self.assertEqual(tuple(out["direction_logits"].shape), (B, 3))
        self.assertEqual(tuple(out["gate"].shape), (B, 7))
        self.assertTrue(torch.allclose(out["gate"].sum(dim=-1), torch.ones(B, device=dev), atol=1e-5))
        # backward pass reaches encoder, experts and gate
        loss = sum(q[..., 1].sum() for q in out["quantiles"].values()) + out["direction_logits"].sum()
        loss.backward()
        self.assertIsNotNone(model.gate[0].weight.grad)
        self.assertIsNotNone(model.experts[0][1].weight.grad)
        self.assertIsNotNone(model.patch_proj["1m"].weight.grad)
        # config_kwargs round-trip rebuilds an equivalent model
        kwargs = model.config_kwargs()
        model2 = MultiTimeframeTransformer(**kwargs).to(dev)
        model2.load_state_dict(model.state_dict())
        model2.eval()
        with torch.no_grad():
            out2 = model2(windows)
        self.assertTrue(torch.allclose(out["direction_logits"], out2["direction_logits"], atol=1e-5))

    def test_rejects_cpu_and_missing_timeframe(self):
        dev = require_cuda()
        T = 300
        c = torch.linspace(1.1, 1.2, T, device=dev)
        o = c.clone()
        h = c + 0.001
        l = c - 0.001
        _, names = extract_timeframe_features(o, h, l, c)
        model = MultiTimeframeTransformer(
            timeframes=["1m"], lookbacks={"1m": 16}, horizons={"1m": [1, 3]},
            feature_names=names, anchor="1m", d_model=16, n_heads=4, n_layers=1, ff_dim=32,
            tokens_per_tf=4, expert_hidden=8,
        ).to(dev)
        with self.assertRaises(ValueError):
            model({})  # missing 1m
        with self.assertRaises(ValueError):
            model({"1m": torch.zeros(2, 16, 72, device=dev)})  # wrong feature dim
        with self.assertRaises(ValueError):
            model({"1m": torch.zeros(2, 8, 73, device=dev)})   # window shorter than lookback
        # legacy construction (no pair/session keys) has no new parameters
        self.assertIsNone(model.pair_emb)
        self.assertIsNone(model.session_proj)
        self.assertEqual(model.config_kwargs()["n_pairs"], 1)
        self.assertFalse(model.config_kwargs()["use_session"])

    def test_pair_embedding_and_session_conditioning(self):
        dev = require_cuda()
        T = 300
        g = torch.Generator(device=dev).manual_seed(13)
        c = (1.1 * torch.exp(torch.cumsum(0.0002 * torch.randn(T, device=dev, generator=g), dim=0))).float()
        o = torch.cat([c[:1], c[:-1]])
        h = torch.maximum(o, c) * 1.001
        l = torch.minimum(o, c) * 0.999
        _, names = extract_timeframe_features(o, h, l, c, blocks=DEFAULT_BLOCKS)
        model = MultiTimeframeTransformer(
            timeframes=["1m"], lookbacks={"1m": 64}, horizons={"1m": [1, 3]},
            feature_names=names, anchor="1m", d_model=32, n_heads=4, n_layers=1,
            ff_dim=64, dropout=0.0, tokens_per_tf=8, expert_hidden=16,
            direction_classes=2, n_pairs=2, use_session=True,
        ).to(dev)
        self.assertIsNotNone(model.pair_emb)
        self.assertIsNotNone(model.session_proj)
        B = 4
        windows = {"1m": 0.1 * torch.randn(B, 64, 73, device=dev, generator=g)}
        pid0 = torch.tensor([0, 0, 1, 1], device=dev)
        pid1 = torch.tensor([1, 1, 0, 0], device=dev)
        session = torch.randn(B, 4, device=dev, generator=g)
        out0 = model(windows, pair_id=pid0, session=session)
        out0b = model(windows, pair_id=pid0, session=session)
        self.assertTrue(torch.allclose(out0["direction_logits"], out0b["direction_logits"], atol=1e-5))
        out_pid = model(windows, pair_id=pid1, session=session)
        out_ses = model(windows, pair_id=pid0, session=-session)
        self.assertFalse(torch.allclose(out0["direction_logits"], out_pid["direction_logits"], atol=1e-6))
        self.assertFalse(torch.allclose(out0["direction_logits"], out_ses["direction_logits"], atol=1e-6))
        with self.assertRaises(ValueError):
            model(windows)  # pair_id/session required in pooled conditioned mode
        with self.assertRaises(ValueError):
            model(windows, pair_id=pid0)  # session missing
        with self.assertRaises(ValueError):
            model(windows, pair_id=torch.full((B,), 2, device=dev), session=session)
        kwargs = model.config_kwargs()
        self.assertEqual(kwargs["n_pairs"], 2)
        self.assertTrue(kwargs["use_session"])
        model2 = MultiTimeframeTransformer(**kwargs).to(dev)
        model2.load_state_dict(model.state_dict())
        model2.eval()
        with torch.no_grad():
            out2 = model2(windows, pair_id=pid0, session=session)
        self.assertTrue(torch.allclose(out0["direction_logits"], out2["direction_logits"], atol=1e-5))


class TestBaselines(unittest.TestCase):
    def test_quantile_stats_climatology_baseline(self):
        dev = require_cuda()
        g = torch.Generator(device=dev).manual_seed(11)
        N, H = 64, 2
        y = torch.randn(N, H, device=dev, generator=g)
        valid = torch.ones(N, H, device=dev, dtype=torch.bool)
        valid[-1, -1] = False
        q_t = torch.tensor([0.1, 0.5, 0.9], device=dev)
        # Climatology quantiles for each horizon.
        clim = torch.stack([torch.quantile(y[:, j], q_t) for j in range(H)], dim=0)   # (H, 3)
        pred = clim.unsqueeze(0).expand(N, H, 3).clone()
        st = _quantile_stats(pred, y, valid, q_t, clim=clim)
        self.assertEqual(set(st), {"n", "pinball", "zero_pinball", "pinball_skill_vs_zero",
                                   "median_rmse", "zero_rmse", "rmse_skill_vs_zero", "median_mae",
                                   "coverage", "interval_width", "clim_pinball", "pinball_skill_vs_clim"})
        self.assertEqual(st["n"], N * H - 1)
        self.assertAlmostEqual(st["pinball"], st["clim_pinball"], places=5)
        self.assertAlmostEqual(st["pinball_skill_vs_clim"], 0.0, places=5)
        self.assertGreater(st["pinball_skill_vs_zero"], 0.0)
        # Per-horizon call with 2-D pred and 1-D clim.
        p0 = pred[:, 0, :]
        st0 = _quantile_stats(p0, y[:, 0], valid[:, 0], q_t, clim=clim[0])
        self.assertAlmostEqual(st0["pinball_skill_vs_clim"], 0.0, places=5)

    def test_binary_roc_auc_ties_and_perfect_ranking(self):
        dev = require_cuda()
        y = torch.tensor([0, 0, 1, 1], device=dev)
        self.assertAlmostEqual(
            _binary_roc_auc(torch.tensor([0.1, 0.2, 0.3, 0.4], device=dev), y), 1.0, places=6
        )
        self.assertAlmostEqual(
            _binary_roc_auc(torch.tensor([0.4, 0.3, 0.2, 0.1], device=dev), y), 0.0, places=6
        )
        # all tied scores -> 0.5; one class missing -> None
        self.assertAlmostEqual(_binary_roc_auc(torch.zeros(4, device=dev), y), 0.5, places=6)
        self.assertIsNone(_binary_roc_auc(torch.rand(4, device=dev), torch.zeros(4, device=dev)))
        # tied pair: scores [0.1, 0.5, 0.5, 0.9] -> AUC 0.875
        self.assertAlmostEqual(
            _binary_roc_auc(torch.tensor([0.1, 0.5, 0.5, 0.9], device=dev), y), 0.875, places=6
        )

    def test_direction_metrics_binary(self):
        dev = require_cuda()
        y = torch.tensor([0, 0, 1, 1, 1, 0], device=dev)
        valid = torch.ones_like(y, dtype=torch.bool)
        prior = torch.tensor([0.5, 0.5], device=dev)
        logits = prior.log().unsqueeze(0).expand(y.numel(), 2)
        dm = _direction_metrics(logits, y, valid, prior=prior, include_hold=False)
        self.assertEqual(dm["n_classes"], 2)
        self.assertEqual(dm["class_names"], ["SELL", "BUY"])
        self.assertEqual(set(dm["predicted_pct"]), {"SELL", "BUY"})
        self.assertAlmostEqual(dm["accuracy"], 0.5, places=6)
        self.assertAlmostEqual(dm["baseline_prior_accuracy"], 0.5, places=6)
        self.assertAlmostEqual(dm["balanced_accuracy"], 0.5, places=4)
        self.assertAlmostEqual(dm["roc_auc"], 0.5, places=6)
        self.assertAlmostEqual(dm["baseline_prior_roc_auc"], 0.5, places=6)
        self.assertEqual(set(dm["roc_auc_ovr"]), {"SELL", "BUY"})
        best = torch.nn.functional.one_hot(y, 2).float() * 10.0
        dm2 = _direction_metrics(best, y, valid, prior=prior, include_hold=False)
        self.assertAlmostEqual(dm2["accuracy"], 1.0, places=6)
        self.assertAlmostEqual(dm2["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(dm2["roc_auc_gain_vs_prior"], 0.5, places=6)
        self.assertAlmostEqual(dm2["predicted_pct"]["SELL"], 50.0, places=5)
        self.assertAlmostEqual(dm2["predicted_pct"]["BUY"], 50.0, places=5)

    def test_direction_prior_baseline(self):
        dev = require_cuda()
        y = torch.tensor([0, 0, 1, 1, 2, 2, 2, 2], device=dev)
        valid = torch.ones_like(y, dtype=torch.bool)
        prior = torch.tensor([0.25, 0.25, 0.50], device=dev)
        logits = prior.log().unsqueeze(0).expand(y.numel(), 3)
        dm = _direction_metrics(logits, y, valid, prior=prior)
        self.assertAlmostEqual(dm["accuracy"], 0.5, places=6)               # majority class 2
        self.assertAlmostEqual(dm["baseline_prior_accuracy"], 0.5, places=6)
        self.assertAlmostEqual(dm["accuracy_gain_vs_prior_pp"], 0.0, places=4)
        self.assertAlmostEqual(dm["brier_improvement_vs_prior"], 0.0, places=4)
        self.assertAlmostEqual(dm["log_loss_improvement_vs_prior"], 0.0, places=4)
        self.assertEqual(dm["predicted_pct"]["BUY"], 100.0)
        self.assertEqual(dm["train_majority_class"], "BUY")
        # A better-than-prior model has positive gain/improvement fields.
        best = torch.nn.functional.one_hot(y, 3).float() * 10.0
        dm2 = _direction_metrics(best, y, valid, prior=prior)
        self.assertAlmostEqual(dm2["accuracy"], 1.0, places=6)
        self.assertGreater(dm2["accuracy_gain_vs_prior_pp"], 0.0)
        self.assertGreater(dm2["brier_improvement_vs_prior"], 0.0)


class TestTripleBarrier(unittest.TestCase):
    def _bars(self, high, low, close):
        dev = require_cuda()
        return (
            torch.tensor(high, device=dev, dtype=torch.float32),
            torch.tensor(low, device=dev, dtype=torch.float32),
            torch.tensor(close, device=dev, dtype=torch.float32),
        )

    def test_long_tp_and_short_sl_first_and_levels(self):
        dev = require_cuda()
        high, low, close = self._bars(
            [100.0, 100.2, 100.0, 100.0, 100.0],
            [100.0, 99.95, 100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0, 100.0, 100.0],
        )
        asof = torch.tensor([0], device=dev)
        tr = triple_barrier_outcomes(high, low, close, asof, horizon=3, tp_bps=10.0, sl_bps=10.0)
        self.assertTrue(bool(tr["valid"][0]))
        self.assertEqual(int(tr["outcomes"][0, LONG]), TP)
        self.assertEqual(int(tr["outcomes"][0, SHORT]), SL)
        self.assertAlmostEqual(float(tr["returns_bps"][0, LONG]), 10.0, places=4)
        self.assertAlmostEqual(float(tr["returns_bps"][0, SHORT]), -10.0, places=4)
        # Realised excursions (bps): up 20, down 5.
        self.assertAlmostEqual(float(tr["tp_targets_bps"][0, LONG]), 20.0, places=2)
        self.assertAlmostEqual(float(tr["sl_targets_bps"][0, LONG]), 5.0, places=2)
        self.assertAlmostEqual(float(tr["tp_targets_bps"][0, SHORT]), 5.0, places=2)
        self.assertAlmostEqual(float(tr["sl_targets_bps"][0, SHORT]), 20.0, places=2)

    def test_same_candle_tie_is_conservatively_sl_first(self):
        dev = require_cuda()
        high, low, close = self._bars(
            [100.0, 100.2, 100.0, 100.0, 100.0],
            [100.0, 99.8, 100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0, 100.0, 100.0],
        )
        asof = torch.tensor([0], device=dev)
        tr = triple_barrier_outcomes(high, low, close, asof, horizon=3, tp_bps=10.0, sl_bps=10.0)
        self.assertEqual(int(tr["outcomes"][0, LONG]), SL)
        self.assertEqual(int(tr["outcomes"][0, SHORT]), SL)

    def test_short_tp_when_price_falls(self):
        dev = require_cuda()
        high, low, close = self._bars(
            [100.0, 100.0, 100.0, 100.0, 100.0],
            [100.0, 99.85, 100.0, 100.0, 100.0],
            [100.0, 100.0, 100.0, 100.0, 100.0],
        )
        asof = torch.tensor([0], device=dev)
        tr = triple_barrier_outcomes(high, low, close, asof, horizon=3, tp_bps=10.0, sl_bps=10.0)
        self.assertEqual(int(tr["outcomes"][0, LONG]), SL)
        self.assertEqual(int(tr["outcomes"][0, SHORT]), TP)
        self.assertAlmostEqual(float(tr["returns_bps"][0, SHORT]), 10.0, places=4)

    def test_timeout_uses_horizon_close_and_invalid_masks(self):
        dev = require_cuda()
        high, low, close = self._bars(
            [100.0, 100.02, 100.03, 100.04, 100.05],
            [100.0, 99.98, 99.97, 99.96, 99.95],
            [100.0, 100.01, 100.02, 100.05, 100.06],
        )
        # anchor 0 valid for H=3; anchor 3 invalid (3+3 >= 5)
        asof = torch.tensor([0, 3], device=dev)
        tr = triple_barrier_outcomes(high, low, close, asof, horizon=3, tp_bps=10.0, sl_bps=10.0)
        self.assertEqual(tr["valid"].tolist(), [True, False])
        self.assertEqual(int(tr["outcomes"][0, LONG]), TIMEOUT)
        self.assertEqual(int(tr["outcomes"][0, SHORT]), TIMEOUT)
        expected = 1e4 * math.log(float(close[3]) / float(close[0]))
        self.assertAlmostEqual(float(tr["returns_bps"][0, LONG]), expected, places=3)
        self.assertAlmostEqual(float(tr["returns_bps"][0, SHORT]), -expected, places=3)
        # invalid row is zero-masked for returns and levels
        self.assertEqual(float(tr["returns_bps"][1].abs().sum()), 0.0)
        self.assertEqual(float(tr["tp_targets_bps"][1].abs().sum()), 0.0)
        self.assertEqual(float(tr["sl_targets_bps"][1].abs().sum()), 0.0)

    def test_empty_anchors_and_cpu_rejection(self):
        dev = require_cuda()
        high, low, close = self._bars([100.0, 100.0], [100.0, 100.0], [100.0, 100.0])
        empty = torch.zeros(0, device=dev, dtype=torch.long)
        tr = triple_barrier_outcomes(high, low, close, empty, horizon=1, tp_bps=5.0, sl_bps=5.0)
        self.assertEqual(tuple(tr["outcomes"].shape), (0, 2))
        self.assertEqual(tuple(tr["returns_bps"].shape), (0, 2))
        with self.assertRaises(RuntimeError):
            triple_barrier_outcomes(high.cpu(), low.cpu(), close.cpu(), torch.tensor([0]), horizon=1)

    def test_trade_settings_validation(self):
        class Cfg(dict):
            def __init__(self, trade):
                super().__init__(research={"cost_bps_per_leg": 0.5})
                self.mtf = {"trade": trade}

        self.assertFalse(trade_settings(Cfg({}))["enabled"])
        s = trade_settings(Cfg({"enabled": True, "horizon_candles": 10, "tp_bps": 4, "sl_bps": 6}))
        self.assertTrue(s["enabled"])
        self.assertAlmostEqual(s["cost_bps"], 1.0)          # default 2 * per-leg cost
        with self.assertRaises(ValueError):
            trade_settings(Cfg({"enabled": True, "horizon_candles": 0}))
        with self.assertRaises(ValueError):
            trade_settings(Cfg({"enabled": True, "tp_bps": 0.0}))
        with self.assertRaises(ValueError):
            trade_settings(Cfg({"enabled": True, "cost_bps": -1.0}))


class TestTradeMetrics(unittest.TestCase):
    def test_policy_stats_after_cost_expectancy(self):
        dev = require_cuda()
        # 2 trades: long wins +4 bps, short stops out -4 bps; cost 1.2
        outcomes = torch.tensor([[TP, TIMEOUT], [TIMEOUT, SL]], device=dev, dtype=torch.long)
        returns = torch.tensor([[4.0, -0.5], [0.2, -4.0]], device=dev, dtype=torch.float32)
        action = torch.tensor([1, -1], device=dev, dtype=torch.long)
        st = _policy_stats(action, outcomes, returns, cost_bps=1.2)
        self.assertEqual(st["n_trades"], 2)
        self.assertEqual(st["n_long"], 1)
        self.assertEqual(st["n_short"], 1)
        self.assertAlmostEqual(st["avg_net_bps_per_trade"], ((4.0 - 1.2) + (-4.0 - 1.2)) / 2.0, places=5)
        self.assertAlmostEqual(st["win_rate"], 0.5, places=6)          # only the long hit TP
        self.assertAlmostEqual(st["total_net_bps"], -2.4, places=5)
        self.assertAlmostEqual(st["profit_factor"], 2.8 / 5.2, places=4)
        # no trades -> None metrics, no crash
        none = _policy_stats(torch.zeros(2, device=dev, dtype=torch.long), outcomes, returns, 1.2)
        self.assertEqual(none["n_trades"], 0)
        self.assertIsNone(none["avg_net_bps_per_trade"])

    def test_trade_metrics_calibrated_prior_matches_baseline(self):
        dev = require_cuda()
        M = 40
        g = torch.Generator(device=dev).manual_seed(5)
        y = torch.randint(0, 3, (M, 2), device=dev, generator=g, dtype=torch.long)
        rets = torch.randn(M, 2, device=dev, generator=g) * 4.0
        tp_tgt = torch.rand(M, 2, device=dev, generator=g) * 6.0
        sl_tgt = torch.rand(M, 2, device=dev, generator=g) * 6.0
        valid = torch.ones(M, device=dev, dtype=torch.bool)
        prior = torch.stack([torch.bincount(y[:, d], minlength=3).double() / M for d in (0, 1)]).float()
        levels = torch.stack([tp_tgt.mean(dim=0), sl_tgt.mean(dim=0)], dim=-1)  # (2,2)
        logits = prior.log().unsqueeze(0).expand(M, 2, 3)
        tm = _trade_metrics(
            logits, levels.expand(M, 2, 2), y, rets, tp_tgt, sl_tgt, valid,
            tp_bps=4.0, sl_bps=4.0, cost_bps=1.2, prior=prior, level_means=levels,
        )
        for dname in ("LONG", "SHORT"):
            d = tm[dname]
            self.assertAlmostEqual(d["accuracy_3class"], d["baseline_prior_accuracy"], places=6)
            self.assertAlmostEqual(d["brier"], d["baseline_prior_brier"], places=6)
            self.assertAlmostEqual(d["log_loss"], d["baseline_prior_log_loss"], places=5)
            self.assertAlmostEqual(d["levels"]["mae_improvement_vs_mean"], 0.0, places=5)
        self.assertAlmostEqual(tm["breakeven_win_rate_after_cost"], (4.0 + 1.2) / 8.0, places=6)
        self.assertIn("policy", tm)
        self.assertIn("always_long", tm["baselines"])


class TestModelTradeHead(unittest.TestCase):
    def test_trade_head_shapes_backward_and_kwargs(self):
        dev = require_cuda()
        T = 300
        g = torch.Generator(device=dev).manual_seed(7)
        c = (1.1 * torch.exp(torch.cumsum(0.0002 * torch.randn(T, device=dev, generator=g), dim=0))).float()
        o = torch.cat([c[:1], c[:-1]])
        h = torch.maximum(o, c) * 1.001
        l = torch.minimum(o, c) * 0.999
        _, names = extract_timeframe_features(o, h, l, c, blocks=DEFAULT_BLOCKS)
        tfs = ["5s", "10s", "30s", "1m", "5m", "15m"]
        model = MultiTimeframeTransformer(
            timeframes=tfs,
            lookbacks={tf: 32 for tf in tfs},
            horizons={tf: [1, 3, 6] for tf in tfs},
            feature_names=names, anchor="5s", d_model=32, n_heads=4, n_layers=1,
            ff_dim=64, dropout=0.0, tokens_per_tf=8, expert_hidden=16, trade_head=True,
        ).to(dev)
        self.assertEqual(model.n_experts, 7)
        B = 2
        windows = {tf: 0.1 * torch.randn(B, 32, 73, device=dev, generator=g) for tf in tfs}
        out = model(windows)
        self.assertEqual(tuple(out["trade_logits"].shape), (B, 2, 3))
        self.assertEqual(tuple(out["trade_levels"].shape), (B, 2, 2))
        self.assertTrue(torch.isfinite(out["trade_logits"]).all())
        self.assertTrue(bool((out["trade_levels"] > 0).all()))
        loss = out["trade_logits"].sum() + out["trade_levels"].sum()
        loss.backward()
        self.assertIsNotNone(model.trade_outcome.weight.grad)
        self.assertIsNotNone(model.trade_level.weight.grad)
        self.assertIsNotNone(model.trade_trunk[0].weight.grad)
        self.assertTrue(model.config_kwargs()["trade_head"])
        model2 = MultiTimeframeTransformer(**model.config_kwargs()).to(dev)
        model2.load_state_dict(model.state_dict())
        model2.eval()
        with torch.no_grad():
            out2 = model2(windows)
        self.assertTrue(torch.allclose(out["trade_levels"], out2["trade_levels"], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
