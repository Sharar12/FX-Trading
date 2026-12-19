"""Collect all multi-horizon forecast runs into artifacts\\forecast_summary.{csv,md}."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401

import pandas as pd  # noqa: E402

INTERVAL_ORDER = ["5s", "10s", "30s", "1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"]
MODEL_ORDER = {"logit": 0, "mlp": 1, "lstm": 2, "gru": 2, "tcn": 3, "transformer": 4}


def collect(artifacts_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for res_path in sorted(artifacts_dir.glob("*/results.json")):
        try:
            res = json.loads(res_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "task" not in res or not str(res.get("task", "")).startswith("next-"):
            continue
        test = res.get("test", {})
        m = test.get("metrics", {})
        data_cfg = res.get("config", {}).get("data", {})
        interval = str(data_cfg.get("interval", ""))
        cum = m.get("cum_corr_by_horizon", {})
        H = int(m.get("horizon", data_cfg.get("horizon", 0) or 0))
        blocks = test.get("block_strategies", {})
        full = blocks.get(str(H), {})
        best_k, best_sharpe = None, float("-inf")
        for k, bt in blocks.items():
            s = bt.get("sharpe", float("nan"))
            if s is not None and s == s and s > best_sharpe:
                best_k, best_sharpe = int(k), float(s)
        rows.append(
            {
                "run": res_path.parent.name,
                "interval": interval,
                "model": res.get("model", ""),
                "pair": data_cfg.get("target_pair", ""),
                "horizon": H,
                "rows": res.get("data", {}).get("rows"),
                "params": res.get("n_parameters"),
                "best_epoch": res.get("best_epoch"),
                "seconds": round(float(res.get("train_seconds", float("nan"))), 1),
                "test_rmse_bps": m.get("rmse_bps"),
                "zero_rmse_bps": m.get("rmse_zero_bps"),
                "skill_vs_zero": m.get("skill_vs_zero"),
                "dir_acc_overall": m.get("dir_acc_overall"),
                "cum_corr_H": cum.get(str(H)),
                "blockH_sharpe": full.get("sharpe"),
                "blockH_gross_sharpe": full.get("gross_sharpe"),
                "blockH_ann_return": full.get("annual_return"),
                "blockH_max_dd": full.get("max_drawdown"),
                "blockH_hit_rate": full.get("hit_rate"),
                "blockH_t_stat": full.get("t_stat"),
                "blockH_exposure": full.get("exposure"),
                "best_block_k": best_k,
                "best_block_sharpe": None if best_k is None else best_sharpe,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["_iv"] = df["interval"].map(lambda x: INTERVAL_ORDER.index(x) if x in INTERVAL_ORDER else 99)
    df["_m"] = df["model"].map(lambda x: MODEL_ORDER.get(str(x).lower(), 9))
    df = df.sort_values(["_iv", "_m", "run"]).drop(columns=["_iv", "_m"]).reset_index(drop=True)
    return df


def _md_table(df: pd.DataFrame, cols: list[str], headers: list[str], nd: int = 4) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if v is None or (isinstance(v, float) and v != v):
                cells.append("")
            elif isinstance(v, float):
                cells.append(f"{v:.{nd}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    artifacts_dir = ROOT / "artifacts"
    df = collect(artifacts_dir)
    if df.empty:
        print("[compare_forecasts] no forecast runs found")
        return
    out_csv = artifacts_dir / "forecast_summary.csv"
    out_md = artifacts_dir / "forecast_summary.md"
    df.to_csv(out_csv, index=False)

    cols = [
        "run", "interval", "model", "pair", "horizon", "rows", "params", "best_epoch", "seconds",
        "test_rmse_bps", "zero_rmse_bps", "skill_vs_zero", "dir_acc_overall", "cum_corr_H",
        "blockH_sharpe", "blockH_gross_sharpe", "blockH_ann_return", "blockH_max_dd",
        "blockH_hit_rate", "blockH_t_stat", "blockH_exposure", "best_block_k", "best_block_sharpe",
    ]
    headers = [
        "run", "interval", "model", "pair", "H", "rows", "params", "best_ep", "sec",
        "rmse_bps", "zero_rmse", "skill", "dir_acc", "cum_corr_H",
        "blkH_sharpe", "blkH_gross", "blkH_ann_ret", "blkH_maxDD", "blkH_hit", "blkH_t",
        "blkH_expo", "best_full_k", "best_k_sharpe",
    ]
    table = _md_table(df, cols, headers, nd=4)
    md = [
        "# Multi-horizon forecast summary (next-100-candle models)",
        "",
        "Each row is one from-scratch GPU model trained to output the next H=100 per-candle",
        "log returns (bps) for the target pair. Evaluated once on the held-out test split;",
        "`blockH_*` is the non-overlapping H-bar block strategy (enter at block start using the",
        "predicted cumulative H-bar return, net of transaction costs).",
        "",
        table,
        "",
        "Full per-step curves and block-strategy sensitivity grids live in each run's `results.json`,",
        "`test_forecasts.npz`, `step_metrics.png`, and `test_block_equity.png`.",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(table)
    print(f"\n[compare_forecasts] wrote {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
