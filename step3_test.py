r"""STEP 3 of 3 - click Run in PyCharm: evaluate the pooled multi-pair 1m model on test.

What it does
------------
1. Loads ``checkpoints/mtf_1m_multi/best.pt`` (written by step2_train_validate.py)
   and rebuilds the exact model architecture from the checkpoint (including
   pair embeddings and session features when present).
2. Rebuilds the same pooled one-minute dataset for the checkpoint's pairs
   (single timeframe 1m, 2048-candle input, 60-candle horizon, per-pair
   chronological splits/embargo and train-only normalization) and uses the
   untouched chronological **test** split (15% of each pair's timeline, after
   validation and the embargo).
3. Prints only two lines: the number of test samples used and the final overall
   direction accuracy (+/- percentage). All other metrics are saved in JSON.
4. Saves all metrics (including baselines, ROC-AUC, per-pair direction metrics,
   fixed non-overlapping subset metrics, trade simulation and the verdict) to
   ``artifacts/mtf_1m_multi/test/results.json``.

The trade P&L is a **simulated barrier evaluation on the test sample** (fixed
TP/SL, conservative SL-first tie handling, flat round-trip cost); it is not a
live-trading profitability claim.

Optional PyCharm Run Parameters (no arguments needed):
    --checkpoint checkpoints/mtf_1m_multi/best.pt --test-samples 1000000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401  (project-local caches/temp on D:)
import torch  # noqa: E402

from fxtrade.config import Config  # noqa: E402
from fxtrade.env import local_path, set_seed  # noqa: E402
from fxtrade.mtf.dataset import prepare_dataset  # noqa: E402
from fxtrade.mtf.evaluation import evaluate_dataset  # noqa: E402
from fxtrade.mtf.train import load_checkpoint  # noqa: E402


def _fmt(v, nd: int = 4) -> str:
    return "n/a" if v is None else f"{float(v):.{nd}f}"


def _pct(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{100.0 * float(v):.{nd}f}%"


def _signed_pct(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{100.0 * float(v):+.{nd}f}%"


def _pct_or_na(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{100.0 * float(v):.{nd}f}%"


def _num_or_na(v, nd: int = 3, signed: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{float(v):+.{nd}f}" if signed else f"{float(v):.{nd}f}"


def build_verdict(metrics: dict) -> dict:
    """Turn the numeric metrics into concise, plain-language statements."""
    ov = metrics.get("overall", {})
    dm = metrics.get("direction", {})
    n_tf = int(ov.get("n_timeframes", 0))
    rmse_gain_pct = 100.0 * float(ov.get("rmse_skill_vs_zero") or 0.0)
    better = int(ov.get("tfs_rmse_better_than_zero", 0))
    better1 = int(ov.get("tfs_rmse_better_by_1pct", 0))
    clim_gain_pct = 100.0 * float(ov.get("pinball_skill_vs_clim") or 0.0)
    zero_gain_pct = 100.0 * float(ov.get("pinball_skill_vs_zero") or 0.0)

    acc_pct = 100.0 * float(dm.get("accuracy") or 0.0)
    prior_acc_pct = 100.0 * float(dm.get("baseline_prior_accuracy") or 0.0)
    majority_pct = 100.0 * float(dm.get("baseline_majority_accuracy") or 0.0)
    bacc_pct = 100.0 * float(dm.get("balanced_accuracy") or 0.0)
    mf1_pct = 100.0 * float(dm.get("macro_f1") or 0.0)
    gain_pp = acc_pct - prior_acc_pct
    brier_imp_pct = 100.0 * float(dm.get("brier_improvement_vs_prior") or 0.0)
    ll_imp_pct = 100.0 * float(dm.get("log_loss_improvement_vs_prior") or 0.0)
    dir_names = [str(n) for n in (dm.get("class_names") or ["SELL", "BUY"])]
    n_dir = max(int(dm.get("n_classes") or len(dir_names)), 1)
    dir_task = "/".join(dir_names)
    chance_pct = 100.0 / float(n_dir)
    pred_pct_map = dm.get("predicted_pct") or {}
    pred_summary = ", ".join(
        f"{name} {100.0 * float((dm.get('predicted_counts') or {}).get(name, 0)) / max(int(dm.get('n') or 0), 1):.2f}%"
        for name in dir_names
    )
    buy_recall = next(
        (100.0 * float(c.get("recall", 0.0)) for c in dm.get("per_class", []) if c.get("class") == "BUY"),
        0.0,
    )
    auc_val = dm.get("roc_auc")
    prior_auc_val = dm.get("baseline_prior_roc_auc")
    auc_txt = "n/a" if auc_val is None else f"{float(auc_val):.4f}"
    prior_auc_txt = "n/a" if prior_auc_val is None else f"{float(prior_auc_val):.4f}"

    if rmse_gain_pct < 1.0:
        point_label = "NONE"
        point_line = (
            f"Point forecast (P50 median): NO material skill vs no-change baseline "
            f"(mean RMSE improvement {rmse_gain_pct:+.2f}% across {n_tf} timeframes; "
            f"{better}/{n_tf} better, {better1}/{n_tf} better by >1%)."
        )
    elif rmse_gain_pct < 3.0:
        point_label = "WEAK"
        point_line = (
            f"Point forecast (P50 median): WEAK improvement vs no-change baseline "
            f"(mean RMSE improvement {rmse_gain_pct:+.2f}%; {better}/{n_tf} timeframes better, "
            f"{better1}/{n_tf} better by >1%)."
        )
    else:
        point_label = "POSITIVE"
        point_line = (
            f"Point forecast (P50 median): improvement vs no-change baseline "
            f"(mean RMSE improvement {rmse_gain_pct:+.2f}%; {better}/{n_tf} timeframes better, "
            f"{better1}/{n_tf} better by >1%)."
        )

    clim_per_tf = [
        100.0 * float(v.get("pooled", {}).get("pinball_skill_vs_clim") or 0.0)
        for v in (metrics.get("forecast") or {}).values()
    ]
    clim_better = sum(1 for v in clim_per_tf if v > 0.0)
    clim_min = min(clim_per_tf) if clim_per_tf else 0.0
    clim_max = max(clim_per_tf) if clim_per_tf else 0.0
    clim_txt = (
        f"{clim_better}/{n_tf} timeframes better, range {clim_min:+.2f}% to {clim_max:+.2f}%"
    )
    if clim_gain_pct <= 0.5:
        interval_label = "NONE_BEYOND_CLIMATOLOGY"
        interval_line = (
            f"Probabilistic intervals (pinball): NO improvement over a naive unconditional "
            f"training-set quantile forecast (skill {clim_gain_pct:+.2f}%, {clim_txt}). The "
            f"{zero_gain_pct:+.2f}% 'skill vs all-zero quantiles' comes mostly from predicting a "
            f"non-zero spread, not from conditioning on the market."
        )
    elif clim_gain_pct < 5.0:
        interval_label = "MODEST_VS_CLIMATOLOGY"
        interval_line = (
            f"Probabilistic intervals (pinball): MODEST skill vs unconditional training-set "
            f"quantiles {clim_gain_pct:+.2f}% ({clim_txt}); the headline "
            f"{zero_gain_pct:+.2f}% 'skill vs all-zero quantiles' mostly reflects predicting a "
            f"non-zero spread against a weak baseline."
        )
    else:
        interval_label = "POSITIVE_VS_CLIMATOLOGY"
        interval_line = (
            f"Probabilistic intervals (pinball): skill vs unconditional training-set quantiles "
            f"{clim_gain_pct:+.2f}% ({clim_txt}); vs the weak all-zero-quantile baseline "
            f"{zero_gain_pct:+.2f}%."
        )

    if gain_pp < 1.0 or bacc_pct < chance_pct or mf1_pct < chance_pct:
        direction_label = "WEAK"
        direction_line = (
            f"Direction ({dir_task}): WEAK. Accuracy {acc_pct:.2f}% vs train-majority baseline "
            f"{prior_acc_pct:.2f}% ({gain_pp:+.2f} pp); balanced accuracy {bacc_pct:.2f}% "
            f"(chance {chance_pct:.2f}%), macro-F1 {mf1_pct:.2f}%; ROC-AUC {auc_txt} "
            f"(train-prior baseline {prior_auc_txt}); predicted shares: "
            f"{pred_summary}; BUY recall {buy_recall:.2f}%."
        )
    else:
        direction_label = "POSITIVE"
        direction_line = (
            f"Direction ({dir_task}): accuracy {acc_pct:.2f}% vs train-majority baseline "
            f"{prior_acc_pct:.2f}% ({gain_pp:+.2f} pp); balanced accuracy {bacc_pct:.2f}% "
            f"(chance {chance_pct:.2f}%); macro-F1 {mf1_pct:.2f}%; ROC-AUC {auc_txt} "
            f"(train-prior baseline {prior_auc_txt}); predicted shares: "
            f"{pred_summary}; BUY recall {buy_recall:.2f}%."
        )

    tm = metrics.get("trade", {}) or {}
    pol = tm.get("policy", {}) or {}
    t_anchor = str(tm.get("anchor_timeframe", metrics.get("dataset", {}).get("anchor", "")))
    t_tp = float(tm.get("tp_bps", 0.0) or 0.0)
    t_sl = float(tm.get("sl_bps", 0.0) or 0.0)
    t_cost = float(tm.get("cost_bps", 0.0) or 0.0)
    t_h = tm.get("horizon_candles")
    n_trades = int(pol.get("n_trades", 0) or 0)
    n_long = int(pol.get("n_long", 0) or 0)
    n_short = int(pol.get("n_short", 0) or 0)
    trade_share_pct = 100.0 * float(pol.get("trade_share", 0.0) or 0.0)
    win_pct = None if pol.get("win_rate") is None else 100.0 * float(pol["win_rate"])
    res_win_pct = None if pol.get("resolved_win_rate") is None else 100.0 * float(pol["resolved_win_rate"])
    avg_net = pol.get("avg_net_bps_per_trade")
    total_net = pol.get("total_net_bps")
    pf = pol.get("profit_factor")
    be_pct = 100.0 * float(tm.get("breakeven_win_rate_after_cost", 0.0) or 0.0)
    neg_ev_n = int(pol.get("selected_negative_ev_count", 0) or 0)
    neg_ev_share = 100.0 * float(pol.get("selected_negative_ev_share", 0.0) or 0.0)
    if not tm or n_trades == 0:
        trade_label = "NO_TRADES"
        trade_line = (
            f"TP/SL trade head (TP +{t_tp:.1f} / SL -{t_sl:.1f} bps over {t_h} {t_anchor} candles, "
            f"cost {t_cost:.1f} bps): the binary BUY/SELL rule selected no trades on this test "
            f"sample, so there is no after-cost trade evidence."
        )
    elif avg_net is not None and float(avg_net) <= 0.0:
        trade_label = "NO_EDGE_AFTER_COST"
        trade_line = (
            f"TP/SL trade head (TP +{t_tp:.1f} / SL -{t_sl:.1f} bps over {t_h} {t_anchor} candles, "
            f"cost {t_cost:.1f} bps): {n_trades:,} trades selected ({trade_share_pct:.2f}% of anchors; "
            f"{n_long:,} BUY / {n_short:,} SELL); TP-first win rate {_num_or_na(win_pct, 2)}% "
            f"(resolved-only {_num_or_na(res_win_pct, 2)}%), average net {float(avg_net):+.3f} bps/trade, "
            f"total {float(total_net):+.1f} bps - NO edge after costs "
            f"(breakeven win rate for this bracket ~{be_pct:.1f}%); selected direction had "
            f"negative EV on {neg_ev_n:,} anchors ({neg_ev_share:.2f}%)."
        )
    elif n_trades < 30:
        trade_label = "INCONCLUSIVE"
        trade_line = (
            f"TP/SL trade head: only {n_trades:,} trades selected on test "
            f"(avg net {float(avg_net):+.3f} bps/trade) - too few to conclude anything."
        )
    else:
        trade_label = "POSITIVE_ON_THIS_SAMPLE"
        trade_line = (
            f"TP/SL trade head (TP +{t_tp:.1f} / SL -{t_sl:.1f} bps over {t_h} {t_anchor} candles, "
            f"cost {t_cost:.1f} bps): {n_trades:,} trades selected ({trade_share_pct:.2f}% of anchors); "
            f"TP-first win rate {_num_or_na(win_pct, 2)}% (resolved-only {_num_or_na(res_win_pct, 2)}%), "
            f"average net {float(avg_net):+.3f} bps/trade, profit factor {_num_or_na(pf, 3)} - positive on "
            f"this test sample (one pair / one seed; not yet a robust or live-trading claim); "
            f"selected direction had negative EV on {neg_ev_n:,} anchors ({neg_ev_share:.2f}%)."
        )

    no = metrics.get("non_overlap") or {}
    no_dm = no.get("direction") or {}
    no_tm = no.get("trade") or {}
    no_pol = no_tm.get("policy") or {}
    no_n = int(no.get("n_anchors", 0) or 0)
    no_stride = int(no.get("stride", 0) or 0)
    no_acc = no_dm.get("accuracy")
    no_bacc = no_dm.get("balanced_accuracy")
    no_auc = no_dm.get("roc_auc")
    no_n_dir = no_dm.get("n")
    no_trades = no_pol.get("n_trades")
    if no_n > 0 and no_acc is not None:
        no_acc_pct = 100.0 * float(no_acc)
        no_bacc_pct = 100.0 * float(no_bacc or 0.0)
        no_auc_txt = "n/a" if no_auc is None else f"{float(no_auc):.4f}"
        no_line = (
            f"Non-overlapping subset (fixed stride {no_stride} anchors, n={no_n:,}, "
            f"direction labels={int(no_n_dir or 0):,}): accuracy {no_acc_pct:.2f}%, "
            f"balanced accuracy {no_bacc_pct:.2f}%, ROC-AUC {no_auc_txt}, "
            f"trade policy {int(no_trades or 0):,} trades."
        )
    else:
        no_acc_pct = None
        no_bacc_pct = None
        no_line = (
            f"Non-overlapping subset (fixed stride {no_stride} anchors): no anchors fell "
            f"in the evaluated sample, so no separate check is reported."
        )

    pairs_used = list(metrics.get("pairs") or [metrics.get("pair") or ""])
    pairs_used = [str(p) for p in pairs_used if p]
    scope_txt = (
        f"{len(pairs_used)} pooled pairs ({', '.join(pairs_used)})"
        if len(pairs_used) > 1
        else f"pair {pairs_used[0] if pairs_used else 'n/a'}"
    )
    economic = (
        "SIMULATED ONLY: fixed TP/SL barriers, conservative same-candle SL-first ties, flat round-trip "
        f"cost, timeout exits at horizon close; {scope_txt}, one configuration and one seed, no slippage/"
        "spread model, no position sizing or live execution - not a profitability claim."
    )
    verdict = {
        "headline": (
            (
                "Pipeline verified end-to-end; on this test sample the model shows no material edge over "
                "naive baselines and its TP/SL trade rule selected no trades, so there is no "
                "after-cost trade evidence."
                if trade_label == "NO_TRADES"
                else "Pipeline verified end-to-end; on this test sample the model shows no material edge over "
                "naive baselines and its TP/SL trade rule is not profitable after costs."
            )
            if (point_label == "NONE" and direction_label == "WEAK"
                and trade_label in ("NO_EDGE_AFTER_COST", "NO_TRADES"))
            else "Pipeline verified end-to-end; see per-metric labels below."
        ),
        "point_forecast": {
            "label": point_label,
            "mean_rmse_improvement_vs_zero_pct": rmse_gain_pct,
            "tfs_better_than_zero": better,
            "tfs_better_by_1pct": better1,
            "n_timeframes": n_tf,
        },
        "interval_forecast": {
            "label": interval_label,
            "pinball_skill_vs_climatology_pct": clim_gain_pct,
            "pinball_skill_vs_all_zero_pct": zero_gain_pct,
            "tfs_better_than_climatology": clim_better,
            "climatology_skill_range_pct": [clim_min, clim_max],
        },
        "direction": {
            "label": direction_label,
            "task": dir_task,
            "n_classes": n_dir,
            "chance_accuracy_pct": chance_pct,
            "accuracy_pct": acc_pct,
            "train_majority_accuracy_pct": prior_acc_pct,
            "test_oracle_majority_accuracy_pct": majority_pct,
            "accuracy_gain_vs_train_majority_pp": gain_pp,
            "balanced_accuracy_pct": bacc_pct,
            "macro_f1_pct": mf1_pct,
            "roc_auc": None if auc_val is None else float(auc_val),
            "train_prior_roc_auc": None if prior_auc_val is None else float(prior_auc_val),
            "roc_auc_gain_vs_train_prior": (
                None if dm.get("roc_auc_gain_vs_prior") is None else float(dm["roc_auc_gain_vs_prior"])
            ),
            "brier_improvement_vs_prior_pct": brier_imp_pct,
            "log_loss_improvement_vs_prior_pct": ll_imp_pct,
            "predicted_share_pct": {name: float((pred_pct_map.get(name) or 0.0)) for name in dir_names},
            "buy_recall_pct": buy_recall,
        },
        "non_overlap": {
            "stride_anchors": no_stride,
            "n_anchors": no_n,
            "direction_n": None if no_n_dir is None else int(no_n_dir),
            "direction_accuracy_pct": no_acc_pct,
            "direction_balanced_accuracy_pct": no_bacc_pct,
            "direction_roc_auc": None if no_auc is None else float(no_auc),
            "trade_policy_trades": None if no_trades is None else int(no_trades),
        },
        "trade": {
            "label": trade_label,
            "n_trades": n_trades,
            "trade_share_pct": trade_share_pct,
            "n_long": n_long,
            "n_short": n_short,
            "tp_first_win_rate_pct": win_pct,
            "resolved_win_rate_pct": res_win_pct,
            "avg_net_bps_per_trade": None if avg_net is None else float(avg_net),
            "total_net_bps": None if total_net is None else float(total_net),
            "profit_factor": None if pf is None else float(pf),
            "breakeven_win_rate_pct": be_pct,
            "selected_negative_ev_count": neg_ev_n,
            "selected_negative_ev_share_pct": neg_ev_share,
            "selected_ev_bps_mean": pol.get("selected_ev_bps_mean"),
            "tp_bps": t_tp,
            "sl_bps": t_sl,
            "cost_bps": t_cost,
            "horizon_candles": t_h,
        },
        "economic": economic,
        "lines": [point_line, interval_line, direction_line, trade_line, no_line],
    }
    return verdict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="STEP 3: test-set evaluation of the trained pooled 1m TP/SL model")
    parser.add_argument("--checkpoint", default="checkpoints/mtf_1m_multi/best.pt")
    parser.add_argument("--pair", default=None, help="restrict test to one pair trained in the checkpoint")
    parser.add_argument("--pairs", default=None, help="comma-separated subset of checkpoint pairs")
    parser.add_argument("--test-samples", type=int, default=None, help="override number of test anchors sampled")
    parser.add_argument("--batch-size", type=int, default=None, help="override evaluation batch size")
    parser.add_argument("--seed", type=int, default=None, help="override sampling seed")
    args = parser.parse_args(argv)
    if args.pair and args.pairs:
        parser.error("use either --pair or --pairs, not both")

    t0 = time.time()
    print("=" * 100)
    print("STEP 3/3  TEST EVALUATION")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available - this project is GPU-only.")
    print(f"GPU        : {torch.cuda.get_device_name(0)}")
    print(f"checkpoint : {local_path(Path(args.checkpoint))}")
    print("=" * 100, flush=True)

    try:
        model, ckpt, dev = load_checkpoint(args.checkpoint)
    except FileNotFoundError as exc:
        raise SystemExit(f"[STEP 3] {exc}")

    cfg = Config(ckpt["cfg"])
    ckpt_pairs = ckpt.get("pairs")
    if not ckpt_pairs:
        ckpt_pair = ckpt.get("pair")
        if isinstance(ckpt_pair, str) and ckpt_pair.upper() not in ("", "MULTI"):
            ckpt_pairs = [ckpt_pair.upper()]
        else:
            ckpt_pairs = [str(p).upper() for p in cfg.mtf.pairs]
    ckpt_pairs = [str(p).upper() for p in ckpt_pairs]
    if args.pair:
        pairs = [args.pair.upper()]
    elif args.pairs:
        pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
    else:
        pairs = list(ckpt_pairs)
    if not pairs:
        raise SystemExit("[STEP 3] no pairs selected for evaluation")
    missing = [p for p in pairs if p not in ckpt_pairs]
    if missing:
        raise SystemExit(
            f"[STEP 3] pairs not trained in checkpoint: {missing} (checkpoint pairs: {ckpt_pairs})"
        )
    pair = pairs[0] if len(pairs) == 1 else "MULTI"
    seed = int(args.seed if args.seed is not None else int(cfg.research.get("seed", 1337)) + 202)
    n_samples = int(args.test_samples if args.test_samples is not None else cfg.mtf.train.get("test_samples", 8192))
    set_seed(seed)

    print(f"loaded epoch {ckpt['epoch']} (trained on pairs {', '.join(ckpt_pairs)}) | n_params={model.num_parameters():,}")
    print(f"test pairs : {', '.join(pairs)} | timeframes: {', '.join(model.timeframes)} | anchors requested: {n_samples}")
    pair_ids = [ckpt_pairs.index(p) for p in pairs]
    ds = prepare_dataset(cfg, pairs=pairs, pair_ids=pair_ids, verbose=True)
    test_pool = int(ds.split_anchors["test"].numel())
    if test_pool == 0:
        raise SystemExit("test split is empty")

    metrics = evaluate_dataset(
        model, ds, "test", cfg,
        n_samples=n_samples, seed=seed, batch_size=args.batch_size, verbose=False,
    )
    verdict = build_verdict(metrics)
    metrics["verdict"] = verdict
    metrics["checkpoint"] = str(local_path(Path(args.checkpoint)))
    metrics["checkpoint_epoch"] = int(ckpt["epoch"])
    metrics["pair"] = pair
    metrics["pairs"] = list(pairs)
    metrics["pair_ids"] = list(pair_ids)
    metrics["model_params"] = int(model.num_parameters())
    metrics["test_pool_anchors"] = test_pool
    metrics["test_split_info"] = ds.split_info.get("test", {})

    test_dir = local_path(cfg.mtf.output.get("test_dir", "artifacts/mtf/test"))
    test_dir.mkdir(parents=True, exist_ok=True)
    out_path = test_dir / "results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Minimal console output: samples evaluated + final overall accuracy only.
    # All other metrics (baselines, trade head, verdict, etc.) are in results.json.
    dsinfo = metrics["dataset"]
    dm = metrics["direction"]
    print(f"samples used     : {dsinfo['evaluated_anchors']:,}")
    print(f"overall accuracy : {_pct(dm.get('accuracy'))}")


if __name__ == "__main__":
    main()
