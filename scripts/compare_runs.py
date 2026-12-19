"""Collect results.json files from artifacts/ into a paper-ready comparison table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fxtrade.env import ARTIFACT_DIR  # noqa: E402


def collect(artifact_dir: Path, exclude: list[str]) -> list[dict]:
    rows = []
    for res_path in sorted(artifact_dir.glob("*/results.json")):
        name = res_path.parent.name
        if any(name.startswith(prefix) or prefix in name for prefix in exclude):
            continue
        try:
            with open(res_path, "r", encoding="utf-8") as f:
                res = json.load(f)
        except Exception as exc:  # pragma: no cover
            print(f"[warn] cannot read {res_path}: {exc}")
            continue
        test = res["test"]
        cls = test["classification"]
        bt = test["backtest"]
        costs = {f"sharpe_cost_{c['cost_bps']:g}bps": c["sharpe"] for c in test.get("cost_sensitivity", [])}
        row = {
            "run": name,
            "source": res.get("config", {}).get("data", {}).get("source", "yahoo"),
            "interval": res.get("config", {}).get("data", {}).get("interval", ""),
            "model": res["model"],
            "params": res["n_parameters"],
            "best_epoch": res["best_epoch"],
            "val_auc": res["val_best"]["classification"]["auc"],
            "val_sharpe": res["val_best"]["backtest"]["sharpe"],
            "test_n": cls["n"],
            "test_acc": cls["accuracy"],
            "test_bacc": cls["balanced_accuracy"],
            "test_precision": cls["precision"],
            "test_recall": cls["recall"],
            "test_f1": cls["f1"],
            "test_auc": cls["auc"],
            "test_brier": cls["brier"],
            "test_logloss": cls["logloss"],
            "test_total_return": bt["total_return"],
            "test_ann_return": bt["annual_return"],
            "test_ann_vol": bt["annual_vol"],
            "test_sharpe": bt["sharpe"],
            "test_max_drawdown": bt["max_drawdown"],
            "test_hit_rate": bt["hit_rate"],
            "test_exposure": bt["exposure"],
            "test_position_changes": bt["n_position_changes"],
            "test_t_stat": bt["t_stat"],
            "test_cost_bps": bt["cost_bps"],
            "test_threshold": bt["threshold"],
        }
        row.update(costs)
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=str(ARTIFACT_DIR))
    parser.add_argument("--exclude", nargs="*", default=["smoke"])
    parser.add_argument("--out-prefix", default=str(ARTIFACT_DIR / "summary"))
    args = parser.parse_args(argv)

    rows = collect(Path(args.artifacts), args.exclude)
    if not rows:
        print("No results.json found under", args.artifacts)
        return

    df = pd.DataFrame(rows)
    order = {"logit": 0, "mlp": 1, "lstm": 2, "gru": 2, "tcn": 3, "transformer": 4}
    df["_order"] = df["model"].map(lambda m: order.get(str(m).lower(), 9))
    df = df.sort_values(["source", "_order", "run"]).drop(columns="_order").reset_index(drop=True)

    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(prefix.with_suffix(".csv"), index=False)

    cols = [
        "run", "source", "interval", "model", "params", "best_epoch", "test_acc", "test_bacc", "test_auc",
        "test_sharpe", "test_ann_return", "test_ann_vol", "test_max_drawdown", "test_hit_rate",
        "test_position_changes", "test_t_stat",
    ]
    cols = [c for c in cols if c in df.columns]
    fmt = df[cols].copy()
    for c in fmt.columns:
        if c not in ("run", "source", "interval", "model", "params", "best_epoch", "test_position_changes"):
            fmt[c] = fmt[c].map(lambda v: f"{v:.4f}" if isinstance(v, float) else v)

    md_lines = [
        "# Experiment summary (out-of-sample test set)",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, r in fmt.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    md = "\n".join(md_lines) + "\n"
    prefix.with_suffix(".md").write_text(md, encoding="utf-8")

    print(md)
    print(f"[saved] {prefix.with_suffix('.csv')}")
    print(f"[saved] {prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
