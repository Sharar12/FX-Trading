"""Temporary validation-only experiment runner (never evaluates the test split)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: F401,E402
from fxtrade.config import set_dotted  # noqa: E402
from fxtrade.mtf.config import load_mtf_config  # noqa: E402
from fxtrade.mtf.train import train_mtf  # noqa: E402

EXPERIMENTS = [
    ("baseline_ce", [1.0, 1.0, 1.0], False),
    ("weights_balanced", [1.38, 0.70, 1.46], False),
    ("weights_strong", [2.0, 1.0, 2.0], False),
    ("balanced_sampling", [1.0, 1.0, 1.0], True),
    ("balanced_sampling_weights", [1.38, 0.70, 1.46], True),
]


def main() -> None:
    results = []
    for name, weights, bal in EXPERIMENTS:
        print(f"\n===== VAL EXPERIMENT: {name} | weights={weights} balanced_sampling={bal} =====", flush=True)
        cfg = load_mtf_config(ROOT / "configs" / "mtf_5s_l64.yaml")
        set_dotted(cfg, "mtf.train.direction_include_hold", True)
        set_dotted(cfg, "mtf.train.direction_class_weights", weights)
        set_dotted(cfg, "mtf.train.balanced_direction_sampling", bal)
        set_dotted(cfg, "mtf.train.epochs", 4)
        set_dotted(cfg, "mtf.train.samples_per_epoch", 32768)
        set_dotted(cfg, "mtf.train.eval_samples", 4096)
        set_dotted(cfg, "mtf.train.early_stopping_patience", 3)
        set_dotted(cfg, "mtf.output.run_dir", f"artifacts/_val_exp/{name}/train_val")
        set_dotted(cfg, "mtf.output.checkpoint_dir", f"checkpoints/_val_exp/{name}")
        summary = train_mtf(cfg, "EURUSD", verbose=True)
        hist = summary.get("history", [])
        best_acc_row = max(hist, key=lambda r: float(r.get("val_dir_acc") or 0.0)) if hist else {}
        best_loss_row = max(hist, key=lambda r: -float(r.get("val_loss") or 1e9)) if hist else {}
        row = {
            "name": name,
            "weights": weights,
            "balanced_sampling": bal,
            "best_epoch_by_val_loss": summary.get("best_epoch"),
            "best_val_loss": summary.get("best_val_loss"),
            "val_acc_at_best_loss": best_loss_row.get("val_dir_acc"),
            "val_bacc_at_best_loss": best_loss_row.get("val_dir_bacc"),
            "val_macro_f1_at_best_loss": best_loss_row.get("val_dir_macro_f1"),
            "best_epoch_by_val_acc": best_acc_row.get("epoch"),
            "best_val_acc": best_acc_row.get("val_dir_acc"),
            "val_loss_at_best_acc": best_acc_row.get("val_loss"),
            "history": [
                {k: r.get(k) for k in ("epoch", "train_loss", "val_loss", "val_dir_acc", "val_dir_bacc", "val_dir_macro_f1")}
                for r in hist
            ],
        }
        results.append(row)
        print(f"RESULT {name}: best_val_loss={row['best_val_loss']:.4f} "
              f"val_acc@best_loss={row['val_acc_at_best_loss']:.4f} "
              f"best_val_acc={row['best_val_acc']:.4f}", flush=True)

    out = ROOT / "artifacts" / "_val_exp" / "comparison.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== VALIDATION COMPARISON (test split untouched) ===")
    print(f"{'name':<28} {'best_ep':>7} {'best_loss':>9} {'acc@best_loss':>13} {'best_acc':>9} {'ep_acc':>7}")
    for r in results:
        print(f"{r['name']:<28} {r['best_epoch_by_val_loss']:>7} {r['best_val_loss']:>9.4f} "
              f"{float(r['val_acc_at_best_loss'] or 0):>13.4f} {float(r['best_val_acc'] or 0):>9.4f} "
              f"{r['best_epoch_by_val_acc']:>7}")


if __name__ == "__main__":
    main()
