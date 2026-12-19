r"""PyCharm-friendly wrapper: train a next-H-candle forecaster (GPU only).

Example:
    .\.venv\Scripts\python.exe scripts\train_forecast.py --config configs\forecast_default.yaml ^
        --set data.interval=1h --run-name forecast_transformer_1h --overwrite
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401  (project-local caches before torch)
from fxtrade.forecast.train import main  # noqa: E402


if __name__ == "__main__":
    main()
