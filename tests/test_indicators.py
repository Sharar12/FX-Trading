"""Unit tests for causal GPU indicators and the 73-feature pipeline."""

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
from fxtrade.features import (  # noqa: E402
    DEFAULT_BLOCKS,
    extract_timeframe_features,
)
from fxtrade.features.ohlcv import OHLCV_FEATURE_NAMES  # noqa: E402

LEGACY_BLOCKS = ("technical", "price_action", "market_structure", "volatility")
from fxtrade.features import indicators as ind  # noqa: E402


def _synthetic_ohlc(T: int = 1000, seed: int = 7):
    """Deterministic positive OHLC random walk on CPU (float64)."""
    g = torch.Generator().manual_seed(seed)
    logc = torch.cumsum(0.00015 * torch.randn(T, generator=g), dim=0)
    c = 1.10 * torch.exp(logc)
    spread = 0.0003 + 0.0004 * torch.rand(T, generator=g).abs()
    o = torch.cat([c[:1] * (1 - 0.0001 * torch.rand(1, generator=g)), c[:-1]])
    hi = torch.maximum(o, c) * (1 + spread)
    lo = torch.minimum(o, c) * (1 - spread)
    return o, hi, lo, c


class TestIndicators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = require_cuda()

    def test_rolling_mean_matches_manual(self):
        x = torch.arange(1.0, 11.0, device=self.dev)
        m = ind.rolling_mean(x, 3)
        self.assertAlmostEqual(float(m[0]), 1.0)
        self.assertAlmostEqual(float(m[1]), 4.0 / 3.0)   # partial window [1,1,2]
        self.assertAlmostEqual(float(m[2]), 2.0)         # [1,2,3]
        self.assertAlmostEqual(float(m[-1]), 9.0)

    def test_ema_is_causal(self):
        x = torch.linspace(1.0, 2.0, 300, device=self.dev)
        a = ind.ema(x, 10)
        cut = 200
        b = ind.ema(x[:cut], 10)
        self.assertTrue(torch.allclose(a[:cut], b, atol=1e-10))

    def test_indicator_ranges(self):
        o, h, l, c = (t.to(self.dev) for t in _synthetic_ohlc(600))
        r = ind.rsi(c, 14)
        self.assertTrue(((r >= 0) & (r <= 100)).all())
        k, d = ind.stochastic(h, l, c, 14, 3)
        self.assertTrue(((k >= 0) & (k <= 100)).all() and ((d >= 0) & (d <= 100)).all())
        adx, pdi, mdi = ind.adx(h, l, c, 14)
        for v in (adx, pdi, mdi):
            self.assertTrue(torch.isfinite(v).all())
            self.assertTrue(((v >= 0) & (v <= 100)).all())
        atr = ind.atr(h, l, c, 14)
        self.assertTrue((atr >= 0).all() and torch.isfinite(atr).all())
        mid, up, low = ind.bollinger(c, 20, 2.0)
        self.assertTrue((up >= mid).all() and (mid >= low).all())
        roc = ind.roc(c, 10)
        self.assertEqual(float(roc[0]), 0.0)

    def test_feature_pipeline_shape_finite_and_causal(self):
        o, h, l, c = (t.to(self.dev) for t in _synthetic_ohlc(1000))
        # Primary input is normalised OHLCV only.
        X0, names0 = extract_timeframe_features(o, h, l, c, blocks=DEFAULT_BLOCKS)
        self.assertEqual(tuple(X0.shape), (1000, len(OHLCV_FEATURE_NAMES)))
        self.assertEqual(names0, list(OHLCV_FEATURE_NAMES))
        self.assertTrue(torch.isfinite(X0).all())
        # Legacy indicator blocks remain available as optional inputs.
        X, names = extract_timeframe_features(o, h, l, c, blocks=LEGACY_BLOCKS)
        self.assertEqual(tuple(X.shape), (1000, 73))
        self.assertEqual(len(names), 73)
        self.assertEqual(len(set(names)), 73)
        self.assertTrue(torch.isfinite(X).all())
        self.assertTrue((X.device.type == "cuda"))

        # Mutating bars at t >= cut must not change features at rows < cut.
        cut = 900
        g = torch.Generator(device=self.dev).manual_seed(123)
        o2, h2, l2, c2 = o.clone(), h.clone(), l.clone(), c.clone()
        scale = 1.0 + 0.01 * torch.randn(1000 - cut, device=self.dev, generator=g)
        o2[cut:] *= scale
        h2[cut:] = h2[cut:] * scale * 1.001
        l2[cut:] = l2[cut:] * scale * 0.999
        c2[cut:] *= scale
        X2, _ = extract_timeframe_features(o2, h2, l2, c2, blocks=LEGACY_BLOCKS)
        self.assertTrue(
            torch.allclose(X[:cut], X2[:cut], atol=1e-5, rtol=1e-5),
            msg="future bars leaked into earlier features",
        )
        self.assertFalse(torch.allclose(X[cut:], X2[cut:]))
        # OHLCV block is also strictly causal.
        X0b, _ = extract_timeframe_features(o2, h2, l2, c2, blocks=DEFAULT_BLOCKS)
        self.assertTrue(torch.allclose(X0[:cut], X0b[:cut], atol=1e-5, rtol=1e-5))
        self.assertFalse(torch.allclose(X0[cut:], X0b[cut:]))

    def test_rejects_invalid_ohlc_and_cpu(self):
        o, h, l, c = (t.to(self.dev) for t in _synthetic_ohlc(50))
        with self.assertRaises(RuntimeError):
            extract_timeframe_features(o.cpu(), h, l, c)
        bad_h = h.clone()
        bad_h[3] = bad_h[3] * 0.5  # high below open/close
        with self.assertRaises(ValueError):
            extract_timeframe_features(o, bad_h, l, c)


if __name__ == "__main__":
    unittest.main()
