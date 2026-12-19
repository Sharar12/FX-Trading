r"""STEP 2 of 3 - click Run in PyCharm: train + validate the pooled multi-pair 1m model.

What it does
------------
1. Loads the local 1-minute streams for the configured pairs (default: 8 FX
   pairs) and builds causal GPU features + train-only normalization per pair
   (Phase 2 pipeline). Default config: ``configs/mtf_1m_multi.yaml``
   (``configs/mtf_1m_l60.yaml`` is the earlier single-pair EURUSD experiment;
   set the editable constants below to match any other config).
2. Pools the eight 1m datasets into one synchronized training set while keeping
   each pair's chronological train / validation / test splits, embargo, and
   train-only normalization separate.  Direction horizon = 60 x 1m candles
   (1 hour) with binary SELL / BUY labels (HOLD removed, no dead zone); fixed
   TP +12 / SL -12 bps triple-barrier labels over the same 60 candles are kept
   as down-weighted auxiliary heads.
3. Creates a randomly initialized custom MultiTimeframeTransformer:
   patch tokenizer per timeframe -> cross-timeframe Transformer encoder ->
   shared representation -> pair embedding + causal UTC session features ->
   7 methodology-specific experts (A technical, B price action/structure,
   C trend/momentum, D mean reversion, E volatility/risk, F statistical/ML,
   H regime) -> learned softmax gate (trainable MoE) -> per-timeframe
   P10/P50/P90 quantile heads + SELL/BUY direction head + TP/SL trade heads.
   No pretrained weights, GPU only.
4. Trains on the pooled chronological training split only; after every epoch it
   evaluates on a fixed subset of the pooled chronological validation split.
   Early stopping keeps the checkpoint with the best validation loss.
5. Saves everything locally:
       checkpoints/mtf_1m_multi/best.pt   best validation checkpoint
       checkpoints/mtf_1m_multi/last.pt   latest epoch checkpoint
       artifacts/mtf_1m_multi/train_val/{history.csv,summary.json,config.yaml}

The console shows one line per epoch (val accuracy, val ROC-AUC, steps, train
and validation loss, seconds; '*' = best epoch) plus the final checkpoint path.
Full metrics/history are in the run directory.  Direction-focused loss weights
(default direction CE 3.0 vs pinball 0.1) down-weight the interval and TP/SL
auxiliary heads for the pooled experiment.

After this file finishes, run ``step3_test.py``.

Optional PyCharm Run Parameters (no arguments needed):
    --pairs EURUSD,GBPUSD --epochs 20 --samples-per-epoch 2000000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import fxtrade.env  # noqa: E402,F401  (project-local caches/temp on D:)
import torch  # noqa: E402

from fxtrade.config import set_dotted  # noqa: E402
from fxtrade.mtf.config import load_mtf_config  # noqa: E402
from fxtrade.mtf.train import train_mtf  # noqa: E402
from fxtrade.mtf.trade import trade_settings  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "mtf_1m_multi.yaml"

# ============================================================================
# EDITABLE TRAINING SETTINGS (change values here and click Run)
# ============================================================================
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURGBP"]
TIMEFRAME = "1m"                 # single timeframe: "1m" (or "5s" for old experiment)

# ---- Input / output (single timeframe only) --------------------------------
INPUT_CANDLES = 2048             # lookback window fed to the model
OUTPUT_CANDLES = 60              # forecast / direction / TP-SL horizon in TIMEFRAME candles

# ---- Training size / schedule ----------------------------------------------
EPOCHS = 20                      # max epochs (patience 4 stops early once val loss stops improving)
SAMPLES_PER_EPOCH = 2_000_000    # pooled anchors sampled per epoch across all pairs
BATCH_SIZE = 2048                # training batch size (steps/epoch shown in table)
EVAL_SAMPLES = 500_000           # validation anchors evaluated each epoch (capped = FULL pooled val split)
EVAL_BATCH_SIZE = 64             # validation batch size
SEED = 1337                      # random seed

# ---- Optimiser --------------------------------------------------------------
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.05
MIN_LR_FRAC = 0.05
AMP = True                       # bfloat16 autocast on GPU
EARLY_STOPPING_PATIENCE = 4      # stop after 4 consecutive epochs without val-loss improvement
MIN_EPOCHS = 2

# ---- Anti-crash / GPU safety ------------------------------------------------
AUTO_BATCH_FALLBACK = True       # on CUDA OOM: halve batch size and retry same batch
MIN_BATCH_SIZE = 4               # smallest batch size the fallback will try
SKIP_NONFINITE_BATCHES = True    # skip a batch with NaN/Inf loss instead of crashing

# ---- Model size (currently small: ~1 GB VRAM with batch 32) ---------------
# Raise D_MODEL / N_LAYERS / FF_DIM / EXPERT_HIDDEN / BATCH_SIZE to use more GPU.
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
FF_DIM = 128
DROPOUT = 0.2
TOKENS_PER_TF = 32               # patches per timeframe (32 tokens for 1m only)
EXPERT_HIDDEN = 64
USE_SESSION_FEATURES = True      # add causal UTC time-of-day/weekday features

# ---- TP/SL triple-barrier trade head (auxiliary, down-weighted) ------------
TP_BPS = 12.0                     # take-profit distance in bps (breakeven win 55%)
SL_BPS = 12.0                     # stop-loss distance in bps
TRADE_COST_BPS = 1.2              # round-trip cost subtracted per trade
TRADE_OUTCOME_WEIGHT = 0.2
TRADE_LEVEL_WEIGHT = 0.02
TRADE_LEVEL_BETA = 1.0

# ---- Loss weights (direction-focused; interval/trade heads auxiliary) ------
PINBALL_WEIGHT = 0.1
DIRECTION_WEIGHT = 3.0
GATE_ENTROPY_WEIGHT = 0.01

# ---- Direction accuracy experiments -----------------------------------------
# False = binary SELL/BUY (HOLD class removed, sign of OUTPUT_CANDLES return).
# True  = 3-class SELL/HOLD/BUY with the +/- direction_cost_bps dead zone.
DIRECTION_INCLUDE_HOLD = False
# Class weights for direction cross-entropy: [SELL, BUY] for binary (2 values),
# or [SELL, HOLD, BUY] (3 values) when DIRECTION_INCLUDE_HOLD = True.
DIRECTION_CLASS_WEIGHTS = [1.0, 1.0]
# Resample each epoch's training anchors to equal counts per direction class.
BALANCED_DIRECTION_SAMPLING = False
# ============================================================================


def _apply_top_settings(cfg) -> None:
    """Copy the editable constants above into the loaded YAML config."""
    def put(key: str, value) -> None:
        set_dotted(cfg, key, value)

    put("research.seed", SEED)
    put("mtf.pairs", list(PAIRS))
    put("mtf.timeframes", [TIMEFRAME])
    put("mtf.anchor", TIMEFRAME)
    put("mtf.lookbacks." + TIMEFRAME, INPUT_CANDLES)
    put("mtf.forecast_horizons." + TIMEFRAME, [OUTPUT_CANDLES])

    put("mtf.model.d_model", D_MODEL)
    put("mtf.model.n_heads", N_HEADS)
    put("mtf.model.n_layers", N_LAYERS)
    put("mtf.model.ff_dim", FF_DIM)
    put("mtf.model.dropout", DROPOUT)
    put("mtf.model.tokens_per_tf", TOKENS_PER_TF)
    put("mtf.model.expert_hidden", EXPERT_HIDDEN)
    put("mtf.model.use_session_features", USE_SESSION_FEATURES)

    put("mtf.train.epochs", EPOCHS)
    put("mtf.train.samples_per_epoch", SAMPLES_PER_EPOCH)
    put("mtf.train.batch_size", BATCH_SIZE)
    put("mtf.train.eval_samples", EVAL_SAMPLES)
    put("mtf.train.eval_batch_size", EVAL_BATCH_SIZE)
    put("mtf.train.lr", LEARNING_RATE)
    put("mtf.train.weight_decay", WEIGHT_DECAY)
    put("mtf.train.grad_clip", GRAD_CLIP)
    put("mtf.train.warmup_frac", WARMUP_FRAC)
    put("mtf.train.min_lr_frac", MIN_LR_FRAC)
    put("mtf.train.amp", AMP)
    put("mtf.train.early_stopping_patience", EARLY_STOPPING_PATIENCE)
    put("mtf.train.min_epochs", MIN_EPOCHS)
    put("mtf.train.auto_batch_fallback", AUTO_BATCH_FALLBACK)
    put("mtf.train.min_batch_size", MIN_BATCH_SIZE)
    put("mtf.train.skip_nonfinite", SKIP_NONFINITE_BATCHES)
    put("mtf.train.direction_horizon", OUTPUT_CANDLES)
    put("mtf.train.pinball_weight", PINBALL_WEIGHT)
    put("mtf.train.direction_weight", DIRECTION_WEIGHT)
    put("mtf.train.direction_include_hold", DIRECTION_INCLUDE_HOLD)
    put("mtf.train.direction_class_weights", list(DIRECTION_CLASS_WEIGHTS))
    put("mtf.train.balanced_direction_sampling", BALANCED_DIRECTION_SAMPLING)
    put("mtf.train.gate_entropy_weight", GATE_ENTROPY_WEIGHT)

    put("mtf.trade.horizon_candles", OUTPUT_CANDLES)
    put("mtf.trade.tp_bps", TP_BPS)
    put("mtf.trade.sl_bps", SL_BPS)
    put("mtf.trade.cost_bps", TRADE_COST_BPS)
    put("mtf.trade.outcome_weight", TRADE_OUTCOME_WEIGHT)
    put("mtf.trade.level_weight", TRADE_LEVEL_WEIGHT)
    put("mtf.trade.level_beta", TRADE_LEVEL_BETA)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="STEP 2: train + validate the pooled 1m direction model")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--pair", default=None, help="override PAIRS with one pair")
    parser.add_argument("--pairs", default=None, help="comma-separated override of PAIRS")
    parser.add_argument("--epochs", type=int, default=None, help="override EPOCHS")
    parser.add_argument("--samples-per-epoch", type=int, default=None, help="override SAMPLES_PER_EPOCH")
    parser.add_argument("--eval-samples", type=int, default=None, help="override EVAL_SAMPLES")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="extra dotted config override key=value")
    args = parser.parse_args(argv)

    cfg = load_mtf_config(args.config, overrides=args.overrides)
    _apply_top_settings(cfg)
    pairs = [str(p).upper() for p in PAIRS]
    if args.pair and args.pairs:
        parser.error("use either --pair or --pairs, not both")
    if args.pair:
        pairs = [args.pair.upper()]
    elif args.pairs:
        pairs = [p.strip().upper() for p in args.pairs.split(",") if p.strip()]
    if not pairs:
        parser.error("at least one pair is required")
    cfg.mtf.pairs = pairs
    epochs = args.epochs if args.epochs is not None else EPOCHS
    samples_per_epoch = args.samples_per_epoch if args.samples_per_epoch is not None else SAMPLES_PER_EPOCH
    eval_samples = args.eval_samples if args.eval_samples is not None else EVAL_SAMPLES
    tset = trade_settings(cfg)
    print("=" * 78)
    print(f"STEP 2/3  TRAIN + VALIDATE  (pooled multi-pair {TIMEFRAME}-only direction model)")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available - this project is GPU-only.")
    print(f"GPU        : {torch.cuda.get_device_name(0)}")
    print(f"pairs      : {', '.join(pairs)} ({len(pairs)} pooled)")
    print(f"input/output: {INPUT_CANDLES} x {TIMEFRAME} candles -> {OUTPUT_CANDLES} candles")
    print(f"timeframes : {', '.join(str(t) for t in cfg.mtf.timeframes)}  (anchor {cfg.mtf.anchor})")
    print(f"model      : d_model={D_MODEL} layers={N_LAYERS} heads={N_HEADS} ff={FF_DIM} "
          f"tokens={TOKENS_PER_TF} pair_emb={'on' if len(pairs) > 1 else 'off'} session={USE_SESSION_FEATURES}")
    dir_names = ["SELL", "HOLD", "BUY"] if DIRECTION_INCLUDE_HOLD else ["SELL", "BUY"]
    print(f"direction  : {' / '.join(dir_names)} ({len(dir_names)} classes"
          f"{', cost dead zone' if DIRECTION_INCLUDE_HOLD else ', HOLD removed, no dead zone'}; horizon {OUTPUT_CANDLES} candles)")
    print(f"loss       : direction={DIRECTION_WEIGHT} pinball={PINBALL_WEIGHT} "
          f"trade_outcome={TRADE_OUTCOME_WEIGHT} trade_level={TRADE_LEVEL_WEIGHT} "
          f"gate_entropy={GATE_ENTROPY_WEIGHT}")
    print(f"training   : epochs={epochs} samples/epoch={samples_per_epoch:,} batch={BATCH_SIZE} "
          f"lr={LEARNING_RATE:.2e}")
    if tset["enabled"]:
        print(f"TP/SL heads: TP +{tset['tp_bps']:.2f} / SL -{tset['sl_bps']:.2f} bps over "
              f"{tset['horizon_candles']} x {cfg.mtf.anchor} candles; round-trip cost {tset['cost_bps']:.2f} bps")
    print("=" * 78, flush=True)

    try:
        summary = train_mtf(
            cfg,
            pairs,
            epochs=epochs,
            samples_per_epoch=samples_per_epoch,
            eval_samples=eval_samples,
            verbose=True,
        )
    except KeyboardInterrupt:
        print("\n[train] interrupted by user; previous last/best checkpoints (if any) are kept.")
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001 - clean console message instead of a traceback
        print(f"\n[train][stopped] {type(exc).__name__}: {exc}")
        print("If this is CUDA out of memory, lower BATCH_SIZE / D_MODEL / N_LAYERS / TOKENS_PER_TF "
              "(or raise MIN_BATCH_SIZE), then run again.")
        raise SystemExit(1)

    print("\n" + "=" * 78)
    print(f"STEP 2 COMPLETE | best epoch {summary['best_epoch']} | best val loss {summary['best_val_loss']:.4f}")
    print(f"Model      : {summary['n_params']:,} total trainable parameters")
    print(f"Checkpoint : {summary['paths']['best_checkpoint']}")
    print("NEXT: open and Run  step3_test.py")
    print("=" * 78)


if __name__ == "__main__":
    main()
