"""GPU feature engineering for FX OHLC data.

`FeatureBuilder` (in `builder.py`) is the original 49-feature, all-pairs panel
featuriser used by the classification and next-100-candle forecast tasks.
The Phase-2 modules extend it with causal, per-timeframe feature blocks:

    ohlcv.py              primary input block: scale-free OHLCV candle features
    indicators.py         causal GPU primitives (SMA/EMA/RSI/MACD/Bollinger/
                          Stochastic/ATR/ADX/ROC/Wilder smoothing)
    technical.py          optional legacy indicator feature block
    price_action.py       optional legacy candlestick / pattern feature block
    market_structure.py   optional legacy swings, BOS, CHoCH, regime flags
    volatility.py         optional legacy volatility / range feature block
    feature_pipeline.py   assembles one (T, F) feature matrix per timeframe
"""

from .builder import (
    OTHER_PAIR_INDICES,
    OTHER_PAIR_SUBSET,
    PAIR_FEATURE_NAMES,
    TIME_FEATURE_NAMES,
    FeatureBuilder,
    _ema,
    _lag_diff,
    _rolling_mean,
    _rolling_std,
    _rolling_var,
)
from .feature_pipeline import BLOCKS, DEFAULT_BLOCKS, FeatureSpec, extract_timeframe_features

__all__ = [
    "FeatureBuilder",
    "PAIR_FEATURE_NAMES",
    "OTHER_PAIR_SUBSET",
    "OTHER_PAIR_INDICES",
    "TIME_FEATURE_NAMES",
    "BLOCKS",
    "DEFAULT_BLOCKS",
    "FeatureSpec",
    "extract_timeframe_features",
    "_rolling_mean",
    "_rolling_var",
    "_rolling_std",
    "_ema",
    "_lag_diff",
]
