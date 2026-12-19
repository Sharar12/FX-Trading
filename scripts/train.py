"""Run training from PyCharm (or any IDE) without needing `python -m`.

Example Run Configuration:
    Script path : D:\\Thesis\\FX Trading\\scripts\\train.py
    Parameters  : --config configs\\transformer_1h.yaml --overwrite
    Working dir : D:\\Thesis\\FX Trading
    Interpreter : D:\\Thesis\\FX Trading\\.venv\\Scripts\\python.exe
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fxtrade.train import main  # noqa: E402

if __name__ == "__main__":
    main()
