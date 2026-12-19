r"""Prepare and validate the multi-timeframe Phase 1-2 dataset (GPU only).

Loads raw Dukascopy parquet per timeframe, cleans/validates every candle,
computes the 73 causal GPU features per timeframe, synchronizes timeframes
point-in-time on the anchor clock, normalises with training-period statistics
only, and reports chronological splits.  Writes a reproducibility manifest to
``data/processed/mtf/manifest.json`` (override with ``--out``).

Examples
--------
    .\.venv\Scripts\python.exe scripts\prepare_mtf.py --timeframes 1h 4h 1d --anchor 1h
    .\.venv\Scripts\python.exe scripts\prepare_mtf.py --pairs EURUSD --timeframes 1m 5m 15m 1h 4h 1d --anchor 1m
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401
import torch  # noqa: E402

from fxtrade.env import local_path, require_cuda, set_seed  # noqa: E402
from fxtrade.mtf import load_mtf_config, prepare_mtf_dataset  # noqa: E402


def _validate_batch(ds, split: str, n: int = 4) -> dict:
    dev = require_cuda()
    b = ds.get_batch(split, min(n, int(ds.split_anchors[split].numel())), torch.Generator(device=dev).manual_seed(1337))
    shapes = {}
    for tf, w in b["windows"].items():
        if w.device.type != "cuda":
            raise RuntimeError(f"{tf}: batch tensor is not on CUDA")
        if not torch.isfinite(w).all():
            raise RuntimeError(f"{tf}: non-finite values in batch")
        exp = (int(b["anchor_idx"].numel()), int(ds.lookbacks[tf]), int(ds.store.timeframes[tf].n_features))
        if tuple(w.shape) != exp:
            raise RuntimeError(f"{tf}: window shape {tuple(w.shape)} != expected {exp}")
        shapes[tf] = list(w.shape)
    return {"batch": int(b["anchor_idx"].numel()), "shapes": shapes}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(ROOT / "configs" / "mtf_default.yaml"))
    parser.add_argument("--pairs", nargs="*", default=None, help="pairs to prepare (default: mtf.pairs)")
    parser.add_argument("--timeframes", nargs="*", default=None, help="timeframes (default: mtf.timeframes)")
    parser.add_argument("--anchor", default=None, help="anchor decision-clock timeframe (default: mtf.anchor)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="dotted config override key=value")
    parser.add_argument("--out", default=None, help="manifest path (default: data/processed/mtf/manifest.json)")
    parser.add_argument("--no-batch-check", action="store_true", help="skip the sample batch smoke check")
    args = parser.parse_args(argv)

    cfg = load_mtf_config(args.config, overrides=args.overrides)
    set_seed(int(cfg.research.get("seed", 1337)))
    dev = require_cuda()
    pairs = [p.upper() for p in (args.pairs or cfg.mtf.pairs)]
    tfs = [str(t) for t in (args.timeframes or cfg.mtf.timeframes)]
    anchor = str(args.anchor or cfg.mtf.anchor)
    out_path = local_path(args.out) if args.out else local_path("data", "processed", "mtf", "manifest.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[prepare_mtf] source={cfg.data.source} pairs={pairs} timeframes={tfs} anchor={anchor} "
        f"device={dev} gpu={torch.cuda.get_device_name(dev)}"
    )
    t0 = time.time()
    report: dict = {
        "task": "multi-timeframe Phase 1-2 data preparation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": cfg.to_dict(),
        "pairs": {},
    }
    for pair in pairs:
        print(f"\n=== {pair} ===")
        ds = prepare_mtf_dataset(cfg, pair=pair, timeframes=tfs, anchor=anchor, verbose=True)
        summary = ds.summary()
        if not args.no_batch_check:
            summary["batch_check"] = {split: _validate_batch(ds, split) for split in ("train", "val", "test")}
        report["pairs"][pair] = summary
        del ds
        torch.cuda.empty_cache()

    report["elapsed_seconds"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n[prepare_mtf] wrote {out_path} ({report['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
