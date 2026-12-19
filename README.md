# FX Trading — GPU-only research pipeline

- **Code (GitHub):** [Sharar12/FX-Trading](https://github.com/Sharar12/FX-Trading) (this repo)
- **Checkpoints & artifacts (Hugging Face):** [qaz1029/FX-Trading](https://huggingface.co/qaz1029/FX-Trading) — trained `checkpoints/` + evaluation `artifacts/` (code is not duplicated there; see the HF model card for download examples)
- **License:** MIT — see [LICENSE](LICENSE)
- **Stack:** Python 3.12 · PyTorch 2.16 (CUDA 13.2) · GPU-only (CUDA required, no CPU fallback)


From-scratch deep learning for FX forecasting, built as a clean starting point for a research
paper. Everything (interpreter, packages, caches, temp files, data, checkpoints, logs, plots)
lives inside this folder; all numerical work (features, training, evaluation, backtest) runs on
the CUDA GPU with no CPU fallback.

> **Doc note (2026-12-19):** this README was checked against src/fxtrade/**, configs/*.yaml and step1-3*.py. Â§5b documents the actual run-script defaults; paper/research_protocol.md Â§11 and paper/literature_review.md were updated to match. Run-script defaults in older paragraphs are noted where they differ.
>
> **Binary decision correction (2026-12-19):** the model has exactly two decisions, **BUY** and **SELL**. There is no HOLD class, HOLD output, dead zone or abstention policy. Every completed 1-minute candle gets a BUY or SELL decision: BUY when `EV_long >= EV_short`, otherwise SELL, and negative selected EV is reported (not suppressed). The primary input is normalised OHLCV (`feature_blocks: [ohlcv]`); the 7 MoE experts are learned pattern experts with no hardcoded technical-indicator identities. Triple-barrier trade targets/classes (`SL_FIRST`, `TIMEOUT`, `TP_FIRST`) for LONG and SHORT and all TP/SL heads/losses are unchanged. Older result tables below that mention HOLD come from earlier 3-class runs and are kept as history only.

Three workflows live here:

1. **Direction classification** (next bar up/down) â€” `scripts\train.py`
2. **Multi-horizon candle forecasting** â€” predict the **next 100 candles** at any interval
   (`5s, 10s, 30s, 1m, 5m, 10m, 15m, 30m, 1h, 4h, 1d`) as a path of 100 per-candle log
   returns â€” `scripts\train_forecast.py`
3. **Multi-timeframe research platform** (six timeframes `1m, 5m, 15m, 1h, 4h, 1d`, plus a 5s
   ladder `5s, 10s, 30s, 1m, 5m, 15m`) â€” first end-to-end click-to-run pipeline in three root-level
   files: `step1_download_data.py` â†’ `step2_train_validate.py` â†’ `step3_test.py` (see Sections 5
   and 5b). Note: `step2_train_validate.py` defaults to the **pooled multi-pair 1m** config
   (`configs/mtf_1m_multi.yaml`), not `mtf_5s.yaml`; pass `--config configs/mtf_5s.yaml` for the 5s
   triple-barrier track, and `step3_test.py --checkpoint checkpoints/mtf_5s/best.pt`. See Â§5b.

### What the code actually implements (summary)

- `src/fxtrade/mtf/model.py` â€” `MultiTimeframeTransformer`: per-TF patch tokenizer (32 patches/TF â†’
  192 tokens for 6 TFs), 3-layer pre-LN cross-TF encoder, mean + per-TF pooled representations,
  7 learned pattern expert MLPs (identical architecture, no hardcoded indicator identities) with a
  learned softmax gate and `fuse_norm`,
  per-TF per-horizon P10/P50/P90 heads (sorted), binary anchor direction head (SELL/BUY only), and an
  optional trade head (`(B,2,3)` outcome logits + softplus `(B,2,2)` TP/SL excursions). Optional
  pair embeddings (`n_pairs > 1`) and 4-dim causal UTC session features (`use_session`). Heads are
  init near zero (std 0.01) so training starts at the zero-forecast baseline.
- `src/fxtrade/mtf/trade.py` â€” `triple_barrier_outcomes`: CUDA-only, entry = as-of close, scans
  `asof+1..asof+H`, LONG/SHORT brackets with fixed TP/SL (bps of entry price), SL-first tie rule,
  TIMEOUT at horizon close, returns gross bps + MFE/MAE excursion targets; `trade_settings`
  validates/enables the head (off by default).
- `src/fxtrade/mtf/labels.py` â€” forward cumulative log returns (bps) and binary SELL/BUY direction
  labels (`direction_labels`; no HOLD class, no dead zone).
- `src/fxtrade/mtf/decision.py` â€” binary BUY/SELL decision helpers: `select_direction_action`
  (BUY if `EV_long >= EV_short`, else SELL) and `direction_from_logits` (SELL/BUY argmax).
- `src/fxtrade/mtf/evaluation.py` â€” `compute_losses` (pinball + direction CE + gate-entropy penalty,
  optional trade CE + SmoothL1 levels), training-only climatology/prior baselines
  (`training_label_baselines`), direction/quantile/trade metrics (accuracy, balanced acc, macro-F1,
  ROC-AUC OvR, Brier, log-loss, ECE 15, per-class, predicted counts, prior comparisons, coverage,
  per-horizon pinball, resolved TP-vs-SL accuracy, excursion MAE vs mean, EV>0 policy with simulated
  P&L and always-on/always-long/short baselines), deterministic sampled split evaluation.
- `src/fxtrade/mtf/train.py` â€” `train_mtf`: builds dataset/model, AdamW + warmup/cosine, bf16
  autocast, grad clip, per-epoch validation on a fixed subset, early stopping (patience 4),
  best/last checkpoints, OOM batch halving, non-finite batch skipping, `history.csv` /
  `metrics.jsonl` / `summary.json`. Checkpoint stores `model_kwargs` so `step3` rebuilds exactly.
- `src/fxtrade/mtf/dataset.py` â€” `prepare_dataset` / `MultiPairMTFDataset`: GPU feature stores,
  point-in-time as-of alignment, train-only normalization, chronological splits with time embargo,
  valid anchor sets, non-overlapping stride subsets, pair-id/session conditioning.
- `src/fxtrade/forecast/models.py` â€” `logit / mlp / lstm / gru / tcn / transformer` (B,W,F) â†’ (B,H).
- `src/fxtrade/forecast/metrics.py` â€” per-step RMSE/MAE/skill/direction, cumulative correlation at
  1/5/10/20/50/H, non-overlapping block backtests (cost on entry+exit, Sharpe/ann return/vol/maxDD/
  Calmar/t-stat/hit rate/exposure), cost and threshold sensitivity grids.
- `src/fxtrade/train.py` + `src/fxtrade/metrics.py` â€” classification loop (BCE, AdamW + warmup/cosine,
  bf16, early stopping, best-checkpoint reload) and GPU metrics/backtest (rank-based ROC-AUC, Brier,
  log-loss, corr, turnover-cost strategy with 0.6 bps/leg default).
- Root scripts â€” `step1_download_data.py` (download + derive + verify), `step2_train_validate.py`
  (trains with hardcoded constants over the YAML), `step3_test.py` (evaluates a checkpoint, writes
  `results.json` + `verdict`).

```
D:\Thesis\FX Trading\
â”œâ”€ activate.ps1              # dot-source: env vars -> project caches, activates .venv, sets PYTHONPATH
â”œâ”€ setup_env.ps1             # one-shot bootstrap (Python 3.12 in .\.python, venv, torch cu132, deps, dukascopy-node)
â”œâ”€ requirements.txt
â”œâ”€ step1_download_data.py    # click-run 1/3: Dukascopy download (1s/1m/1h) + derived bars + file check
â”œâ”€ step2_train_validate.py   # click-run 2/3: MTF train/val (defaults to pooled multi-pair 1m; --config configs/mtf_5s.yaml for 5s)
â”œâ”€ step3_test.py             # click-run 3/3: held-out test eval -> results.json + verdict (defaults to checkpoints/mtf_1m_multi/best.pt)
â”œâ”€ configs/
â”‚  â”œâ”€ default.yaml           # classification base config
â”‚  â”œâ”€ forecast_default.yaml  # next-H-candles forecasting base config (H=100)
â”‚  â”œâ”€ mtf_default.yaml       # 1m research platform config (quantile + direction heads, trade head off)
â”‚  â”œâ”€ mtf_5s.yaml            # 5s TP/SL config: 5s anchor ladder, triple-barrier trade head + levels
├── mtf_1m_multi.yaml      # pooled 8-pair 1m config (what step2 defaults to; d_model 64, binary direction, +/-12 bps auxiliary trade heads)
├── mtf_1m_l60.yaml         # single-pair 1m, 60-candle direction experiment
└── mtf_5s_l64.yaml        # 5s variant (d_model 64 / lookback 64)
â”‚  â”œâ”€ {logit,mlp,lstm,tcn,transformer}_1h*.yaml   # classification experiment configs
â”‚  â””â”€ forecast_{logit,mlp,lstm,tcn,transformer}.yaml  # forecasting model configs
â”œâ”€ src/fxtrade/
â”‚  â”œâ”€ env.py                 # project-local paths, cache redirection, CUDA-only guards, seeding
â”‚  â”œâ”€ config.py              # YAML config + dotted CLI overrides
â”‚  â”œâ”€ features/builder.py    # 49-feature all-pairs feature builder (classification + forecast task)
â”‚  â”œâ”€ features/indicators.py # causal GPU indicator primitives
â”‚  â”œâ”€ features/ohlcv.py     # primary OHLCV feature block (11 causal features)
â”‚  â”œâ”€ features/{technical,price_action,market_structure,volatility}.py  # optional legacy 73-feature blocks
â”‚  â”œâ”€ features/feature_pipeline.py  # per-timeframe causal feature pipeline
â”‚  â”œâ”€ metrics.py             # GPU classification metrics + strategy backtest
â”‚  â”œâ”€ plots.py               # training / equity plots (PNG in run dir)
â”‚  â”œâ”€ train.py               # classification training, early stopping, test evaluation
â”‚  â”œâ”€ data/paths.py          # data/raw/<source>/<interval>/ resolution
â”‚  â”œâ”€ data/download.py       # Yahoo Finance FX downloader -> parquet
â”‚  â”œâ”€ data/dataset.py        # alignment, splits + embargo, GPU normalisation/windowing
â”‚  â”œâ”€ data/cleaning.py       # OHLCV validation/cleaning + audit report
â”‚  â”œâ”€ data/ingestion.py      # raw parquet loading with provenance metadata
â”‚  â”œâ”€ data/synchronization.py # point-in-time multi-timeframe as-of alignment
â”‚  â”œâ”€ mtf/store.py           # GPU timeframe feature store / as-of indexing / window gather
â”‚  â”œâ”€ mtf/dataset.py         # synchronized MTF dataset, train-only normalisation, splits
â”‚  â”œâ”€ mtf/config.py          # MTF config loader (base configs/mtf_default.yaml)
â”‚  â”œâ”€ mtf/labels.py          # GPU forward-return targets (bps) + cost-dead-zone direction labels
â”‚  â”œâ”€ mtf/trade.py           # GPU triple-barrier TP/SL outcomes (LONG/SHORT) + MFE/MAE targets
â”‚  â”œâ”€ mtf/model.py           # MultiTimeframeTransformer: patch tokens, 7 experts, learned gate, heads (+trade head)
â”‚  â”œâ”€ mtf/evaluation.py      # pinball/direction losses, GPU metrics, deterministic split evaluation
â”‚  â”œâ”€ mtf/train.py           # train/validation loop, early stopping, checkpoints, history
â”‚  â”œâ”€ forecast/bars.py       # resample Dukascopy 1s/1m/1h streams into all 11 intervals
â”‚  â”œâ”€ forecast/dataset.py    # GPU features + next-H-candle return path targets
â”‚  â”œâ”€ forecast/models.py     # logit/mlp/lstm/gru/tcn/transformer -> (B, H) path forecast
â”‚  â”œâ”€ forecast/metrics.py    # per-step RMSE/skill/direction, cumulative corr, block backtests
â”‚  â”œâ”€ forecast/plots.py      # training curves, per-step quality, block equity plots
â”‚  â”œâ”€ forecast/train.py      # forecasting training loop, evaluation, artifacts
â”‚  â””â”€ models/                # classification models (logit, mlp, lstm, gru, tcn, transformer)
â”œâ”€ paper/                    # literature_review.md, references.bib, research_protocol.md
â”œâ”€ tests/                    # GPU unit + integration tests for Phases 1-2 (test_mtf_model.py has 29 tests)
├── test_mtf_model.py       # MTF model/trade/label/loss/eval unit tests (29)
├── test_mtf.py, test_mtf_multi.py, test_indicators.py, test_cleaning_sync.py
└── (also scripts/inspect_data.py, scripts/run_val_experiments.py)
â”œâ”€ scripts/
â”‚  â”œâ”€ verify_env.py          # checks local interpreter, cache dirs, CUDA kernel
â”‚  â”œâ”€ download_data.py       # Yahoo downloader CLI
â”‚  â”œâ”€ download_dukascopy.py  # Dukascopy downloader CLI (1s / 1m / 1h / 1d via dukascopy-node)
â”‚  â”œâ”€ build_bars.py          # resample base streams -> 5s,10s,30s,5m,10m,15m,30m,4h,1d
â”‚  â”œâ”€ run_experiments.ps1    # classification: download + train all models + comparison table
â”‚  â”œâ”€ compare_runs.py        # -> artifacts/summary.{csv,md}
â”‚  â”œâ”€ train.py               # classification training wrapper (PyCharm-friendly)
â”‚  â”œâ”€ train_forecast.py      # next-100-candles training wrapper (PyCharm-friendly)
â”‚  â”œâ”€ predict_next.py        # load best.pt -> next 100 candles CSV + PNG
â”‚  â”œâ”€ run_forecast.ps1       # intervals x models forecasting runner
â”‚  â”œâ”€ compare_forecasts.py   # -> artifacts/forecast_summary.{csv,md}
â”‚  â””â”€ prepare_mtf.py         # Phase 1-2 MTF dataset preparation + validation manifest
â”œâ”€ tools/dukascopy-node/     # local npm install of dukascopy-node@1.52.0 (inside the project)
â”œâ”€ data/raw/yahoo/           # OHLC parquet per pair + manifest.json (Yahoo source)
â”œâ”€ data/raw/dukascopy/       # OHLC parquet per pair for each interval (Dukascopy source)
â”œâ”€ artifacts/<run>/          # best.pt, last.pt, history.csv, metrics.jsonl, results.json,
â”‚                            # predictions, training_curves.png, equity/step plots
â”œâ”€ artifacts/mtf/train_val/  # MTF train/val: config.yaml, history.csv, metrics.jsonl, summary.json
â”œâ”€ artifacts/mtf/test/       # MTF test: results.json
â”œâ”€ checkpoints/mtf/          # best.pt + last.pt for the MTF model
â”œâ”€ .python/ .venv/ .cache/   # interpreter, venv, all caches/temp (git-ignored)
```

## 1. Environment

Verified stack (installed by `setup_env.ps1`):

| Component | Version / location |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 11.9 GiB, `sm_120` |
| Python | 3.12.13, managed install in `.\.python` (not C:) |
| Virtualenv | `.\.venv` (interpreter: `D:\Thesis\FX Trading\.venv\Scripts\python.exe`) |
| PyTorch | `2.16.0+cu132` (CUDA 13.2 build, from `https://download.pytorch.org/whl/cu132`) |
| Libraries | numpy 2.5, pandas 3.1, pyarrow 26, scipy 1.18, scikit-learn 1.10, matplotlib 3.11, pyyaml |
| Node.js | v24.13.0 already on D: (`D:\Apps\Node.js`), used only for `dukascopy-node` data downloads |
| dukascopy-node | 1.52.0 installed under `tools\dukascopy-node` (npm cache `.cache\npm`, data cache `.cache\dukascopy`) |

`uv.exe` itself is a bootstrap tool on C:, but every directory it writes to is redirected into
this folder via `activate.ps1` (`UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR`, `TMP/TEMP`, `TORCH_HOME`,
`PIP_CACHE_DIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR`, `HF_HOME`, `npm_config_cache`, ...).
`src/fxtrade/env.py` repeats this redirection inside Python, so imports are safe even if the
shell was not activated (PyCharm runs work without activating).

**New shell:**
```powershell
cd "D:\Thesis\FX Trading"
. .\activate.ps1
python scripts\verify_env.py
```

**Recreate from zero:** `.\setup_env.ps1` (creates `.python`, `.venv`, installs torch + deps +
dukascopy-node, runs `scripts/verify_env.py`).

**GPU-only policy:** `env.require_cuda()` raises if CUDA is unavailable; `env.assert_cuda()` guards
every tensor passed into models/metrics; model parameters are checked to be on CUDA; no `.cpu()`
calls exist in training/eval/backtest except for writing final scalar logs and prediction tables.
The only host-side steps are file/network I/O and matplotlib rendering.

## 2. Data

Two interchangeable sources, same parquet schema
`timestamp (UTC, tz-naive), open, high, low, close, volume`:

### 2a. Dukascopy (default, used by the forecasting task)

Free historical FX data served by the `dukascopy-node` CLI (<https://www.dukascopy-node.app>).
`scripts\download_dukascopy.py` drives it and converts its epoch-ms CSVs to parquet in
`data/raw/dukascopy/<interval>/<PAIR>.parquet`.

- Pairs: `EURUSD, GBPUSD, USDJPY, AUDUSD, USDCHF, USDCAD, NZDUSD, EURGBP` (bid prices, with volume)
- **Base streams downloaded from Dukascopy:**
  - `1h` â€” 2003-05-01 .. today (~146k bars/pair, ~23 years; some pairs start Aug 2003)
  - `1m` â€” 2021-01-01 .. today (5 years, ~2.2M bars/pair)
  - `1s` â€” last 30 days (~1.0-1.1M bars/pair)
- **Derived intervals** (built locally by `scripts\build_bars.py`, UTC epoch-aligned OHLCV
  resampling: open=first, high=max, low=min, close=last, volume=sum, empty buckets dropped):

  | interval | built from | interval | built from |
  |---|---|---|---|
  | `5s` | `1s` | `15m` | `1m` |
  | `10s` | `1s` | `30m` | `1m` |
  | `30s` | `1s` | `4h` | `1h` |
  | `5m` | `1m` | `1d` | `1h` |
  | `10m` | `1m` | `1h` | native |

```powershell
# download the base streams (skip --force for already-downloaded pairs)
python scripts\download_dukascopy.py --interval 1h --from 2003-05-01 --force
python scripts\download_dukascopy.py --interval 1m --from 2021-01-01 --force
python scripts\download_dukascopy.py --interval 1s --from 2026-11-19 --force

# resample 1s/1m/1h into the other 9 intervals
python scripts\build_bars.py
python scripts\build_bars.py --intervals 5m 15m 4h 1d --force
```

Options: `--pairs EURUSD GBPUSD --price-type ask --to 2026-12-01 --keep-csv`. Node/npm caches
stay inside the project (`--cache-path .cache\dukascopy`, `npm_config_cache=.cache\npm`).
To feed the classification task with Dukascopy data set `data.source: dukascopy` in the config
(`configs\*_dukascopy.yaml`).

### 2b. Yahoo Finance (classification baseline)

Free Yahoo chart data via `scripts\download_data.py` (no API key), stored in
`data/raw/yahoo/<interval>/<PAIR>.parquet`:

- `1h`: last 730 days -> ~17.3k bars per pair
- `1d`: 2010-01-01 .. today -> ~4.4k daily bars per pair (explicit `period1/period2`)

```powershell
python scripts\download_data.py --interval both
```

All pairs are aligned on the union of timestamps and forward-filled; a `gap_log` feature marks
session/weekend gaps.

## 3. Classification pipeline (`scripts\train.py`)

1. **Features (GPU, float64 -> float32, causal).** Target pair (16): log returns 1/2/4/8/24/72,
   realised vol (12/48), log vol ratio, RSI(14), MACD hist, Bollinger z (20), range, body, CLV,
   momentum. Each other pair (4): ret_1, ret_4, ret_24, vol_48. Time (5): hour sin/cos, dow sin/cos,
   log gap. **49 features**, causal, vectorised torch ops on GPU.
2. **Splits + embargo.** Chronological 70/15/15 row split; gap of `window + horizon + gap_bars`
   rows between splits so no window or label overlaps across splits.
3. **Normalisation.** Per-feature z-score from training rows only, clipped to [-8, 8].
4. **Labels.** Direction of `log(close_{t+h}/close_t)`; zero-return samples dropped.
5. **Windowing.** Each sample = trailing `window=96` bars of 49 features `(W, F)`, gathered on GPU
   via `tensor.unfold`.
6. **Models (from scratch).** `logit` (50 params), `mlp` (~23k), `lstm` (2-layer 128, ~271k),
   `tcn` (4 dilated causal blocks, ~403k), `transformer` (3 encoder layers, d_model 128, 4 heads,
   learned positional embeddings, ~417k).
7. **Training.** BCE-with-logits, AdamW, warmup + cosine, grad clip, bfloat16 autocast, early
   stopping on val loss, best checkpoint reloaded for test.
8. **Evaluation.** Accuracy, balanced accuracy, precision/recall/F1, Brier, log loss, ROC AUC,
   correlation; backtest: long if `p_up > 0.5 + threshold`, short if `< 0.5 - threshold`,
   `net_t = pos_t * fwd_ret_t - |pos_t - pos_{t-1}| * cost_bps / 1e4` (0.6 bps one-way default),
   total/annual return, ann. vol, Sharpe, t-stat, max DD, Calmar, hit rate, exposure, turnover,
   plus cost (0â€“2 bps) and threshold sensitivity grids.

### Running classification

```powershell
. .\activate.ps1
python scripts\train.py --config configs\transformer_1h.yaml --run-name transformer_1h
python scripts\train.py --config configs\tcn_1h.yaml --run-name tcn_w64 --set data.window=64 --set train.lr=0.0005
.\scripts\run_experiments.ps1 -SkipDownload -Overwrite
python scripts\compare_runs.py
```

### Classification results (Yahoo, seed 1337, hourly, window 96, horizon 1)

Out-of-sample test: 2165 bars, 2026-07-30 .. 2026-12-18. Cost 0.6 bps one-way.

| run | params | best epoch | test acc | bal. acc | AUC | net Sharpe | ann. return | max DD | hit rate | pos. changes | t-stat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logit_1h | 50 | 27 | 0.5192 | 0.5172 | 0.5216 | -2.65 | -0.141 | -0.064 | 0.519 | 394 | -1.56 |
| mlp_1h | 23,041 | 1 | 0.5182 | 0.5190 | 0.5205 | -4.73 | -0.236 | -0.093 | 0.518 | 498 | -2.79 |
| lstm_1h | 270,977 | 4 | 0.5330 | 0.5287 | 0.5270 | -1.36 | -0.076 | -0.042 | 0.533 | 362 | -0.80 |
| tcn_1h | 403,073 | 3 | 0.4984 | 0.5108 | 0.5223 | -4.82 | -0.240 | -0.097 | 0.498 | 422 | -2.84 |
| transformer_1h | 416,513 | 4 | 0.5279 | 0.5218 | **0.5322** | **+0.39** | **+0.020** | -0.024 | 0.528 | 404 | 0.23 |

Transformer detail: gross Sharpe 2.86, net Sharpe 0.39 at 0.6 bps; cost sensitivity
(0 / 0.3 / 0.6 / 1.0 / 1.5 / 2.0 bps) -> Sharpe 2.86 / 1.62 / 0.39 / -1.25 / -3.28 / -5.26.
Full tables in `artifacts/<run>/results.json` and `artifacts/summary.md`.

## 4. Multi-horizon candle forecasting â€” next 100 candles at any interval

**Task.** For a context window of the last `window=96` candles (all 8 pairs, 49 GPU features),
the model outputs **100 per-candle log returns** in basis points for the target pair:

```
pred[t, j]  ~=  1e4 * log( close[t+1+j] / close[t+j] ),   j = 0 .. 99
```

Summing the first k outputs gives the forecast log return from `close[t]` to `close[t+k]`, so one
trained model serves per-candle, cumulative-path and k-candle block evaluation. Forecast close
prices are `close[t] * exp(cumsum(pred) / 1e4)`.

**Targets.** `Y[t, :]` is the realised vector of 100 per-candle returns; every sample in the
validation/test split is followed by 100 real future candles inside its own split (splits are
separated by `window + horizon` bars, so no label leaks across splits).

**Models (from scratch, `H` outputs).**

| name | architecture | params (1h) |
|---|---|---:|
| `logit` | linear regression on the latest bar's 49 features -> 100 outputs | 5,000 |
| `mlp` | 2 hidden layers (128) GELU + dropout on the latest bar -> 100 | 28,772 |
| `lstm` | LSTM(2 layers, 128) encoder over the 96-candle window -> linear head to 100 | 299,948 |
| `tcn` | 4 dilated causal conv blocks (d=1,2,4,8), GELU, LayerNorm -> linear head to 100 | 429,924 |
| `transformer` | 3-layer encoder over the 96 context candles + 100 learned future-step queries decoded by a 2-layer Transformer decoder cross-attending to the encoded history | 826,881 |

**Loss.** Smooth-L1 (Huber, `beta` configurable) over all 100 steps in bps; AdamW, warmup +
cosine, grad clip, bfloat16 autocast, early stopping on validation loss.

**Evaluation (GPU, on the held-out test split).**

- Per-step and overall RMSE (bps) vs the zero-forecast baseline, forecast skill
  `1 - MSE / MSE_zero`; directional accuracy overall and per step; cumulative-path Pearson
  correlation at horizons 1, 5, 10, 20, 50, 100 candles.
- **Block strategies:** at the start of each non-overlapping k-candle block, go long if the
  predicted cumulative return over the next k candles exceeds `threshold_bps`, short if below
  `-threshold_bps`, flat otherwise; hold the block; net return
  `pos * realised_block_return - |pos| * 2 * cost_bps` (0.6 bps per trade leg by default).
  `k` grid: 1, 5, 10, 30, 60, 100 candles; annualised using the actual bars-per-year of the
  interval; cost (0..2 bps) and threshold grids in `results.json`.

### Running the forecasting experiments

```powershell
. .\activate.ps1

# one model on one interval
python scripts\train_forecast.py --config configs\forecast_transformer.yaml --set data.interval=1h --run-name forecast_transformer_1h

# any interval of: 5s 10s 30s 1m 5m 10m 15m 30m 1h 4h 1d
python scripts\train_forecast.py --config configs\forecast_lstm.yaml --set data.interval=15m --run-name forecast_lstm_15m

# all models x all intervals (rebuilds derived bars from base streams first) + summary table
.\scripts\run_forecast.ps1 -Overwrite
.\scripts\run_forecast.ps1 -Intervals 1h,4h,"1d" -Models logit,mlp,lstm,tcn,transformer -SkipBuild -Overwrite
# note: quote "1d" in PowerShell (an unquoted 1d is parsed as the number 1)

# predict the next 100 candles from the latest data using a trained checkpoint
python scripts\predict_next.py --checkpoint artifacts\forecast_transformer_1h\best.pt

# rebuild the forecast comparison table only
python scripts\compare_forecasts.py
```

Each run writes to `artifacts\forecast_<model>_<interval>\`:
`config.yaml`, `history.csv`, `metrics.jsonl`, `best.pt` (includes model weights, config,
feature names, normalisation stats, window/horizon), `last.pt`, `results.json` (metrics,
per-step curves, block strategies, sensitivity grids, data summary), `test_forecasts.npz`
(`timestamps`, `pred`, `y` as `(N, 100)` float32 arrays in bps), `training_curves.png`,
`step_metrics.png`, `test_block_equity.png`.

`scripts\predict_next.py` loads a `best.pt`, rebuilds features from the latest raw files on the
GPU and writes `next_100.csv` (`step, timestamp_utc, pred_ret_bps, pred_cum_ret_bps, pred_close`)
and `next_100_candles.png` next to the checkpoint.

Forecast results (EURUSD, seed 1337, rtifacts/forecast_summary.md; 100-step horizon, block strategy
at the best k per run; skill = 1 - MSE/MSE_zero, cum_corr_H = correlation of cumulative path at H).
All runs have skill ~ 0 and ~50% direction accuracy: the 100-step path is essentially unpredictable
at this sample size, so treat the sweep as an infrastructure check, not evidence of edge.

| run | interval | rmse_bps | skill | dir_acc | cum_corr_H | best_k sharpe |
|---|---|---|---:|---:|---:|---:|
| forecast_logit_5s / mlp / lstm / tcn / transformer | 5s | ~0.286 | ~0 | ~0.50 | ~0 | -99 to -111 |
| forecast_logit_10s / mlp / lstm / tcn / transformer | 10s | ~0.388 | ~0 | ~0.50 | ~0 | -43 to -65 |
| forecast_*_30s | 30s | ~0.656 | ~0 | ~0.50 | ~0 | -5 to -38 |
| forecast_logit_1h / mlp / lstm / tcn / transformer | 1h | ~8.667 | ~0 | ~0.50 | 0.01-0.11 | 0.03-0.40 |
| forecast_*_4h | 4h | ~16.55 | ~0 | ~0.50 | ~-0.16 to 0.09 | 0.16-1.13 |
| forecast_*_1d | 1d | ~40.14 | ~0 | ~0.50 | ~-0.23 to 0.07 | -0.58 to 1.34 |

Full per-step curves and cost/threshold sensitivity grids are in each run's esults.json,
	est_forecasts.npz, step_metrics.png and 	est_block_equity.png.

## 5. Multi-timeframe research platform (Phases 1-3: first end-to-end pipeline)

A second, research-grade track extends the pipeline toward the six-timeframe forecasting and
decision-support project described in `paper/research_protocol.md`: six synchronised timeframes
(`1m, 5m, 15m, 1h, 4h, 1d`), specialist expert branches, a custom multi-timeframe Transformer,
trainable MoE gating, calibrated BUY/SELL probabilities (binary only), a triple-barrier trade planner and
cost-aware backtesting.

**Status: Phases 1-2 are complete and a simplified first version of Phase 3-6 has been
implemented and run end-to-end** â€” forward-return quantile heads (long-history 1m config,
`configs/mtf_default.yaml`) and a new **5-second TP/SL triple-barrier track**
(`configs/mtf_5s.yaml`: anchor 5s, timeframes 5s/10s/30s/1m/5m/15m, LONG/SHORT outcome
probabilities over fixed TP/SL barriers + TP/SL excursion-distance regression). It is a
working baseline, not the final research system: statistical/ML baselines, calibration/conformal
prediction, the full trade planner, backtests and ablations are still to do. First results and
their caveats are in "First end-to-end MTF pipeline" and "5-second TP/SL (triple-barrier) pipeline"
below.

Documentation:

- `paper/literature_review.md` â€” Phase 1 literature review, research gaps, hypotheses H1-H7
  (distinguishes published findings from untested project hypotheses).
- `paper/references.bib` â€” BibTeX for every cited work.
- `paper/research_protocol.md` â€” data limitations, point-in-time alignment formula, feature
  definitions, triple-barrier/calibration/MoE/trade-planner formulations, architecture diagram,
  feasibility, evaluation protocol and phase roadmap.

New code (first end-to-end MTF pipeline, in addition to the Phase 1-2 modules below):

| path | role |
|---|---|
| `src/fxtrade/mtf/labels.py` | GPU causal forward-return targets `1e4*log(close[asof+h]/close[asof])` with validity mask; binary SELL/BUY labels (no HOLD, no dead zone) |
| `src/fxtrade/mtf/decision.py` | binary BUY/SELL policy: select the higher EV side (BUY on ties), never HOLD; reports negative selected EV |
| `src/fxtrade/mtf/model.py` | `MultiTimeframeTransformer`: per-TF patch tokenizer (32 patches/TF â†’ 192 tokens, shared positional + TF embeddings), 3-layer cross-TF Transformer encoder, 7 learned pattern experts over the pooled causal OHLCV features (no hardcoded technical-indicator identities), learned softmax gate, per-TF P10/P50/P90 heads; binary SELL/BUY direction head and optional TP/SL trade heads (LONG/SHORT 3-class outcome logits + softplus LONG/SHORT TP/SL excursion distances in bps) |
| `src/fxtrade/mtf/evaluation.py` | pinball + binary direction cross-entropy + gate-entropy/load-balance losses, plus optional trade outcome CE and smooth-L1 excursion loss; GPU-only metrics (pinball skill vs all-zero and vs unconditional training-set quantile "climatology" baseline, median RMSE/MAE vs no-change, 80% interval coverage, accuracy/balanced accuracy/macro-F1/Brier/log-loss/ECE, train-majority/class-prior baselines, gate weights/entropy); trade metrics (LONG/SHORT 3-class accuracy, TP-vs-SL resolved accuracy, base rates, Brier/log-loss vs training prior, excursion MAE vs mean baseline, simulated EV>0 policy after cost with win rate/avg net bps/profit factor, always-long/short and always-on baselines); deterministic batch evaluation; `training_label_baselines` estimates all baselines from training labels only |
| `src/fxtrade/mtf/train.py` | AdamW + warmup/cosine, bf16 autocast, grad clip, per-epoch validation on a fixed subset, early stopping, best/last checkpoints, `history.csv` / `metrics.jsonl` / `summary.json` |
| `src/fxtrade/mtf/dataset.py` (extended) | `MTFDataset.sample_anchors` / `gather_batch` attach forward-return labels and validity masks on the GPU; `TimeframeStore` keeps raw `high/low/close` tensors |
| `configs/mtf_default.yaml` | 1m research platform config (long-history six timeframes, quantile + direction heads, trade head off) |
| `configs/mtf_5s.yaml` | 5s TP/SL config: timeframes 5s,10s,30s,1m,5m,15m (anchor 5s), shorter lookbacks, 0.5-day embargo, `mtf.trade` TP +4 / SL âˆ’4 bps over 180 candles (15 min), cost 1.2 bps, output dirs `checkpoints/mtf_5s` and `artifacts/mtf_5s` (old 1m artifacts/checkpoints preserved) |
| `src/fxtrade/mtf/trade.py` | GPU triple-barrier simulation for LONG and SHORT brackets (`1e4*log`-free threshold touches on future high/low, conservative same-candle SL-first tie rule, TIMEOUT at horizon close, validity mask) plus realised MFE/MAE excursion targets in bps and `mtf.trade` validation |
| `step1_download_data.py`, `step2_train_validate.py`, `step3_test.py` | root-level click-to-run PyCharm entry points (see below) |
| `tests/test_mtf_model.py` | unit tests: label validity/causality boundary, dead-zone classes, triple-barrier LONG/SHORT outcomes, same-candle SL-first tie rule, timeout close return, validity masking and CPU rejection, trade-settings validation, after-cost policy expectancy/profit factor, calibrated-prior trade metrics, model/trade-head shapes/backward/kwargs rebuild, climatology pinball baseline and direction class-prior baseline (full suite: 29+ tests; 	est_mtf_model.py alone has 29, 	est_mtf.py / 	est_mtf_multi.py / 	est_indicators.py / 	est_cleaning_sync.py add more) |

New code (Phase 1-2):

| path | role |
|---|---|
| `src/fxtrade/data/cleaning.py` | OHLCV validation/cleaning with a full audit report (dedupe, UTC normalisation, OHLC repair, extreme-move/gap counts) |
| `src/fxtrade/data/ingestion.py` | raw parquet loading with source/provenance metadata and SHA-256 |
| `src/fxtrade/data/synchronization.py` | point-in-time as-of alignment: a candle is usable iff `bar_open + duration <= decision_time`; staleness age recorded; no synthetic bars |
| `src/fxtrade/features/indicators.py` | causal GPU indicator primitives (SMA/EMA/RSI/MACD/Bollinger/Stochastic/ADX/ATR/ROC) |
| `src/fxtrade/features/ohlcv.py` | primary input block: 11 causal, scale-free OHLCV features (no mandatory indicators) |
| `src/fxtrade/features/{technical,price_action,market_structure,volatility}.py` | optional legacy indicator feature blocks (23 + 15 + 22 + 13 = 73 causal features) |
| `src/fxtrade/features/ohlcv.py` | primary input block: 11 causal, scale-free OHLCV candle features (returns, open/high/low relative, body/wicks, range, volume) |
| `src/fxtrade/features/feature_pipeline.py` | assembles the `(T, F)` float32 tensor per timeframe on CUDA, finite-checked; default block is `ohlcv` only, legacy 73-feature indicator blocks remain optional |
| `src/fxtrade/mtf/store.py` | `TimeframeStore` (GPU features, availability timestamps, searchsorted as-of index, window gather) and `MultiTimeframeStore` |
| `src/fxtrade/mtf/dataset.py` | `prepare_mtf_dataset`: train-only normalisation, chronological 70/15/15 splits with embargo, valid anchor sets, synchronized batch gathering |
| `configs/mtf_default.yaml` | MTF universe, timeframes, initial lookbacks (1m 2048, 5m 1024, 15m 512, 1h 512, 4h 256, 1d 128), horizons, splits |
| `scripts/prepare_mtf.py` | CLI: prepare/validate the real multi-timeframe dataset and write `data/processed/mtf/manifest.json` |
| `tests/` | unit + integration tests: indicators/causality, cleaning, point-in-time as-of sync, GPU store, real EURUSD 1h/4h/1d dataset invariants |

The pre-existing 49-feature `FeatureBuilder` (used by classification and the next-100-candle
forecast task) now lives in `src/fxtrade/features/builder.py` and is re-exported from
`fxtrade.features`; all earlier scripts are unchanged.

```powershell
# MTF unit + integration tests (GPU required; ~4 s)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# validate/prepare the 6-timeframe dataset for EURUSD (writes manifest with cleaning reports,
# normalisation stats, split counts and batch smoke checks)
.\.venv\Scripts\python.exe scripts\prepare_mtf.py --pairs EURUSD --timeframes 1m 5m 15m 1h 4h 1d --anchor 1m

# quick subset (works with whatever is currently built)
.\.venv\Scripts\python.exe scripts\prepare_mtf.py --pairs EURUSD --timeframes 1h 4h 1d --anchor 1h --out data\processed\mtf\manifest_1h_4h_1d.json
```

Phase 2 guarantees (covered by tests): features are causal (mutating future bars leaves all
earlier feature rows unchanged); higher-timeframe candles are used only after their close;
decision anchors use windows from completed bars for every timeframe; normalisation statistics
come from bars available at or before the training cutoff only; splits are chronological with a
2-day embargo; all numeric tensors and batches live on CUDA.

**Data-preparation status (2026-12-19).** The full six-timeframe dataset has been prepared and
validated for the five focus pairs (`EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD`) with 5 years of 1m
history (2021-01-03 .. 2026-12-18). EURUSD, for example, yields ~1.546M train / 0.332M validation
/ 0.330M test usable 1m decision anchors, each with synchronised windows sized
`(2048, 1024, 512, 512, 256, 128)` x 73 features; the manifest with per-pair splits,
normalisation statistics and batch smoke checks is `data/processed/mtf/manifest.json`.
`5m/10m/15m/30m` derived bars have been rebuilt from the 5-year `1m` stream and `4h/1d` from `1h`
for all eight downloaded pairs (the five focus pairs plus USDCHF, NZDUSD, EURGBP).

### First end-to-end MTF pipeline (click-to-run in PyCharm)

Three root-level scripts require no arguments. Open each in PyCharm, right-click **Run**, wait
for it to finish, then run the next. The working directory must be the project root.

| step | script | what it does | main outputs |
|---|---|---|---|
| 1 | `step1_download_data.py` | downloads the base Dukascopy streams (`1s` from 2026-11-19, `1m` from 2021-01-01, `1h` from 2003-05-01) for the focus pairs (existing files skipped; pass `--force` to re-download base streams, which takes ~30 min), rebuilds derived candles `5s, 10s, 30s, 5m, 10m, 15m, 30m, 4h, 1d` (`force=True`), and verifies that the files for both the 5s and 1m model configs exist | `data/raw/dukascopy/<interval>/<PAIR>.parquet` |
| 2 | `step2_train_validate.py` | **defaults to `configs/mtf_5s.yaml`** (anchor 5s; timeframes 5s, 10s, 30s, 1m, 5m, 15m): loads data on GPU (~8 s), train-only feature normalisation, builds quantile/direction labels plus fixed-barrier TP/SL trade labels (TP +4 / SL âˆ’4 bps over 180Ã—5s = 15 min, cost 1.2 bps), constructs `MultiTimeframeTransformer` with trade head from scratch, trains on the chronological train split, validates each epoch on a fixed subset, early-stops, saves best/last checkpoints | `checkpoints/mtf_5s/best.pt`, `checkpoints/mtf_5s/last.pt`, `artifacts/mtf_5s/train_val/{config.yaml,history.csv,metrics.jsonl,summary.json}` |
| 3 | `step3_test.py` | loads `checkpoints/mtf_5s/best.pt`, rebuilds the dataset, evaluates 8,192 deterministically sampled anchors of the untouched chronological test split on GPU; prints dataset/sample counts, percentage metrics, per-timeframe and per-horizon forecast tables vs all-zero and unconditional-climatology baselines, direction/gate tables with class-prior baselines, **TP/SL trade table** (LONG/SHORT outcome base rates, accuracy, Brier/NLL vs prior, excursion MAE vs mean, simulated EV>0 trade rule after cost, always-long/short baselines), and a plain-language verdict; saves all metrics | `artifacts/mtf_5s/test/results.json` |

Everything numerical runs on CUDA; only I/O, scalar logging and printing happen on the host.
Optional Run Parameters (all have defaults): step 1 `--pairs EURUSD --force`; step 2
`--pair EURUSD --config configs/mtf_5s.yaml --epochs 12 --samples-per-epoch 16000 --eval-samples 4096 --set key=value`;
step 3 `--checkpoint checkpoints/mtf_5s/best.pt --test-samples 8192`. (For the old 1m config:
step 2 `--config configs/mtf_default.yaml --samples-per-epoch 12800`; step 3
`--checkpoint checkpoints/mtf/best.pt` â€” the old 1m checkpoint and `artifacts/mtf/test/results.json` are untouched.)

**First results (EURUSD, seed 1337, default config; best validation epoch 1 of 5, 52.6 s training
on the RTX 5070 Ti Laptop GPU, 2,296,140 parameters).** Splits (UTC): train 1,546,024 anchors
2021-01-11 06:00 .. 2025-03-07 01:41; validation 331,711 anchors 2025-03-09 21:01 .. 2026-01-28
19:52; test 330,056 anchors 2026-01-30 19:52 .. 2026-12-18 22:00. Validation metrics use 4,096
sampled anchors per epoch; test metrics use 8,192 sampled anchors, evaluated once after training.

| timeframe | pinball (bps) | zero-forecast pinball | pinball skill | median RMSE | zero-forecast RMSE | 80% coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1m | 0.5712 | 0.8608 | 0.3364 | 2.898 | 2.895 | 0.769 |
| 5m | 1.3151 | 1.9804 | 0.3359 | 6.591 | 6.590 | 0.830 |
| 15m | 2.3118 | 3.4862 | 0.3369 | 11.272 | 11.283 | 0.821 |
| 1h | 4.6962 | 7.1566 | 0.3438 | 21.737 | 21.786 | 0.826 |
| 4h | 9.1870 | 14.1619 | 0.3513 | 41.306 | 41.461 | 0.832 |
| 1d | 22.3626 | 36.3560 | 0.3849 | 99.042 | 102.249 | 0.815 |
| mean | 6.7407 | 10.6670 | 0.3482 | 30.474 | â€” | 0.816 |

Direction head on the 1m anchor at the 12-candle horizon (SELL/HOLD/BUY with a Â±1.2 bps dead zone
= round-trip cost at 0.6 bps per leg), test n = 8,192:

| metric | value |
|---|---:|
| accuracy | 0.4539 |
| always-HOLD baseline accuracy (this sample) | 0.4178 |
| balanced accuracy | 0.3908 |
| macro-F1 | 0.3358 |
| Brier score (multiclass) | 0.6257 |
| log loss | 1.0405 |
| ECE (15 bins) | 0.0197 |
| class support SELL / HOLD / BUY | 2445 / 3423 / 2324 |
| predicted counts SELL / HOLD / BUY | 1521 / 6354 / 317 |
| recall SELL / HOLD / BUY | 0.238 / 0.878 / 0.056 |

Validation at the selected epoch 1: loss 9.426 (pinball 8.367, direction CE 1.040, gate penalty),
pinball skill 0.3376, median RMSE 39.24 bps, 80% coverage 0.831, direction accuracy 0.4216,
balanced accuracy 0.4256, macro-F1 0.3623. Validation loss then worsened in epochs 2-5 (9.525,
9.634, 11.462, 11.609) while the training loss on 12,800 anchors per epoch fell from 12.031 to
7.426, so early stopping selected the epoch-1 checkpoint after epoch 5. The learned gate weights
on test averaged A 0.076, B 0.078, C 0.073, D 0.076, E 0.368, F 0.222, H 0.107 (entropy 1.723,
max share 0.368 vs uniform 0.143): the gate is trainable and not collapsed onto a single expert,
leaning toward E volatility/risk and F statistical/ML.

**Baselines, sample counts and printed verdict (from `step3_test.py` / `results.json`).** Dataset
totals printed by step 3: 2,219,535 1m anchor rows; 2,207,791 usable split anchors
(train 1,546,024 | validation 331,711 | test 330,056); 11,744 excluded for look-back warm-up /
embargo; 8,192 test anchors evaluated (2.48% of the 330,056 test anchors); valid (anchor, horizon)
entries per timeframe: 1m 40,960 | 5m 40,957 | 15m 40,946 | 1h 40,911 | 4h 40,751 | 1d 39,716;
direction n = 8,192. Baselines use 65,536 training anchors only (no test labels):

- **Unconditional training-set return quantiles ("climatology") for pinball:** model skill is
  **+2.68% on average** (5/6 timeframes better; range -1.93% at 1d to +4.85% at 1m), versus
  +34.82% against the weak all-zero-quantile baseline. The large headline pinball skill mostly
  reflects predicting a non-zero spread, not market conditioning.
- **Direction class-prior baseline:** train class prior is SELL 31.42% / HOLD 36.65% / BUY 31.93%
  (train-majority HOLD, test accuracy 41.78%). The model's 45.39% accuracy is +3.60 pp above it;
  balanced accuracy 39.08%, macro-F1 33.58%, Brier 0.6257 vs prior 0.6600 (5.20% lower), log loss
  1.0405 vs prior 1.0888 (4.44% lower); it predicts HOLD 77.56% of the time and recalls only
  5.64% of BUY cases.

Printed verdict: point forecast â€” **no material skill** vs no-change (+0.62% mean RMSE
improvement; 4/6 timeframes positive, only 1d above 1%); intervals â€” **modest** (+2.68% vs
climatology); direction â€” **weak**; economic/trading â€” **not evaluated**.

**Honest interpretation of these first numbers.** This is a working baseline that demonstrates
the full train â†’ validate â†’ test pipeline; it is **not** evidence of forecast skill or
profitability. The point (median) RMSE is essentially the no-change forecast, and against an
unconditional quantile baseline the interval improvement is only +2.7% on average. The direction
head mostly predicts HOLD, rarely BUY, and its balanced accuracy / macro-F1 are weak despite
test-sample accuracy 3.6 pp above the train-majority rate. The reported metrics are one seed, one
pair (EURUSD), sampled chronological split subsets without block-bootstrap or Diebold-Mariano
standard errors; no costs were charged to a trading strategy because no trade planner or
backtest has been implemented yet.

### 5-second TP/SL (triple-barrier) pipeline â€” current focus

The 5-second track trains the same `MultiTimeframeTransformer` on **5-second anchor candles**
(timeframe ladder `5s, 10s, 30s, 1m, 5m, 15m`; lookbacks 2048/1024/512/512/256/128; horizons
5s `[1,3,6,12,24,60]`, others `[1,3,6,12,24]`; 0.5-day embargo; config `configs/mtf_5s.yaml`)
with two extra heads per anchor:

* **TP/SL outcome head** â€” for a LONG and a SHORT bracket, the probabilities of the three classes
  `SL_FIRST / TIMEOUT / TP_FIRST` over fixed barriers TP **+4 bps** and SL **âˆ’4 bps** scanned over
  the next **180 Ã— 5s candles (15 minutes)**. Entry is the anchor close; a barrier is touched when
  a future candle high/low crosses the threshold; when both are touched in the same candle the
  conservative rule is **SL first**; otherwise the trade TIMEOUTs at the horizon-close return.
  Loss: 3-class cross-entropy, averaged over LONG and SHORT.
* **TP/SL excursion head** â€” regresses the realised maximum favourable / adverse excursion
  (MFE/MAE, in bps) for both directions, trained with smooth-L1 (`beta=1`), as a TP/SL distance
  estimate (the "where to place TP and SL" signal).

The test script also simulates an after-cost rule: `EV_d = p(TP)Â·TP âˆ’ p(SL)Â·SL âˆ’ cost` with a flat
round-trip cost of **1.2 bps** (0.6 bps/leg); the binary rule selects BUY if `EV_long >= EV_short`,
otherwise SELL (no HOLD and no positive-EV threshold; negative selected EV is reported). Timeout exits are paid at the actual horizon-close return in
the P&L simulation (the EV rule itself assumes 0 gross bps for timeouts â€” a documented
approximation).

**Run (EURUSD, seed 1337, RTX 5070 Ti Laptop GPU, 2,314,329 parameters including the trade head;
training 76.4 s, early stop after epoch 5 with best checkpoint epoch 1).** 5s data covers only
`2026-11-19 .. 2026-12-18` (~30 days): 337,728 5s anchor rows; 319,085 usable split anchors
(train 233,727 â€” 2026-11-19 04:16 .. 2026-12-10 09:54 UTC; validation 42,258 â€” 2026-12-10 21:55 ..
2026-12-15 15:09 UTC; test 43,100 â€” 2026-12-16 03:09 .. 2026-12-18 22:00 UTC); 18,643 excluded for
look-back warm-up / embargo. Validation uses 4,096 anchors; test evaluates 8,192 anchors (19.01% of
the test split; seed 1539); direction n = 8,186; valid trade labels n = 8,166. All baselines are
estimated on 65,536 **training** anchors only.

| timeframe | pinball (bps) | climatology pinball | pinball skill vs climatology | pinball skill vs all-zero | median RMSE | no-change RMSE | 80% coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5s | 0.2462 | 0.2547 | +3.3% | +34.4% | 1.258 | 1.256 | 76.9% |
| 10s | 0.2603 | 0.2707 | +3.8% | +34.3% | 1.271 | 1.268 | 75.8% |
| 30s | 0.4490 | 0.4701 | +4.5% | +35.3% | 2.159 | 2.155 | 75.4% |
| 1m | 0.6232 | 0.6540 | +4.7% | +35.6% | 2.963 | 2.957 | 76.9% |
| 5m | 1.4331 | 1.4892 | +3.8% | +35.5% | 6.747 | 6.806 | 76.4% |
| 15m | 2.7237 | 2.7890 | +2.3% | +36.6% | 12.211 | 12.607 | 67.2% |
| mean | 0.9559 | 0.9879 | +3.7% | +35.3% | 4.435 | â€” | 74.8% |

Anchor 5s per-horizon: pinball 0.0692 (h=1), 0.1164 (3), 0.1638 (6), 0.2364 (12), 0.3471 (24),
0.5448 (60); skill vs climatology +1.5% / +1.9% / +2.8% / +3.1% / +3.1% / +4.2%; median RMSE is
essentially the no-change RMSE (skills âˆ’0.2% to âˆ’0.3%).

Direction head (5s, 60 candles = 5 min, Â±1.2 bps dead zone), n = 8,186: accuracy **49.27%** vs
train-majority baseline 48.66% (+0.61 pp), balanced accuracy 37.93%, macro-F1 33.95%, Brier
0.6086 vs class-prior 0.6330 (3.85% lower), log loss 1.0196 vs 1.0508 (2.96% lower), ECE 0.0304.
Class support SELL 2,111 (25.79%) / HOLD 3,983 (48.66%) / BUY 2,092 (25.56%); predicted SELL 444
(5.42%) / HOLD 6,421 (78.44%) / BUY 1,321 (16.14%); recall SELL 5.92% / HOLD 87.32% / BUY 20.55%.
Train prior SELL 24.64% / HOLD 51.83% / BUY 23.52%.

**TP/SL trade head on test (TP +4 / SL âˆ’4 bps, horizon 180Ã—5s = 15 min, cost 1.2 bps; n = 8,166
valid labels; class order SL_FIRST / TIMEOUT / TP_FIRST).**

| direction | 3-class accuracy | TP-vs-SL resolved accuracy | TP-first rate | TIMEOUT rate | SL-first rate | Brier vs prior | log loss vs prior | excursion MAE vs mean baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LONG | 56.58% | 27.42% | 24.4% | 50.5% | 25.1% | 0.5197 vs 0.6287 | 0.8861 vs 1.0446 | 1.86 vs 2.01 bps (+7.61%) |
| SHORT | 56.37% | 26.58% | 25.1% | 50.5% | 24.4% | 0.5201 vs 0.6287 | 0.8864 vs 1.0446 | 1.85 vs 2.01 bps (+7.72%) |

Training base rates: LONG SL 22.13% / TIMEOUT 56.83% / TP 21.04%; SHORT SL 21.04% / TIMEOUT 56.83% /
TP 22.13%. Mean predicted probabilities: LONG SL 27.25% / TIMEOUT 50.17% / TP 22.58%; SHORT SL
22.56% / TIMEOUT 50.17% / TP 27.28% (the head's argmax is usually TIMEOUT; average probabilities put ~50%
on TIMEOUT vs a 56.83% base rate and ~22â€“27% on each of TP/SL). TP excursion: predicted 2.05 vs realised 2.82 bps (LONG), 2.37 vs
3.01 (SHORT); SL excursion: predicted 2.40 vs realised 3.01 (LONG), 2.06 vs 2.82 (SHORT) â€” the level
head under-predicts large excursions while beating the constant-mean baseline MAE by ~7.6%.

**Simulated after-cost trade rule selected 0 trades** on the test sample (`NO_TRADES`): mean
predicted p(TP) and p(SL) are too close for `EV_d = p(TP)Â·4 âˆ’ p(SL)Â·4 âˆ’ 1.2` to be positive in
either direction. Reference always-trade baselines on the same labels: always-long 8,166 trades,
TP-first win rate 24.43%, average net **âˆ’1.206 bps/trade**, profit factor 0.400; always-short win
rate 25.10%, average net **âˆ’1.194 bps/trade**, profit factor 0.405; always-on best direction âˆ’1.199
bps/trade, PF 0.403. For symmetric Â±4 bps barriers with 1.2 bps cost, the resolved-win breakeven
rate is 65.0% (the naive base win rate is ~48â€“49%, before any model edge).

**Honest interpretation of the 5s TP/SL results (must accompany these numbers).**

* **Win rate is not classification accuracy.** A "TP hit" is a trade outcome (win rate); the
  model's resolved TP-vs-SL accuracy here is only ~27% â€” i.e. its argmax class is usually TIMEOUT
  and its ranking of TP vs SL is weak. Its probabilistic outcome forecasts do beat the training
  prior on Brier/log-loss (~15â€“17% lower) and show modest calibration, but that is not enough to
  pay the 1.2 bps cost.
* **No evidence of a profitable TP/SL strategy after costs.** The EV rule chose zero trades, and
  the unconditional always-long/short benchmarks lose ~1.2 bps per trade after a 1.2 bps round-trip
  cost. The absolute excursion levels (~2â€“3 bps predicted vs ~2.8â€“3.0 bps realised average MFE/MAE
  over 15 min) are barely above the cost, and the model shrinks them.
* **Severe overfitting / tiny data.** Training loss fell from 4.36 to 2.61 over 5 epochs while
  validation loss worsened from 4.10 to 7.24; early stopping kept epoch 1. 5s data is only ~30
  days, the test split is ~3 days, and results are one pair / one seed / one fixed barrier setting.
  No block-bootstrap, no multi-seed, no walk-forward folds, no spread/slippage model, no position
  sizing; results are simulated barrier outcomes on sampled anchors, not a live-trading backtest.

**Honest interpretation of the 5s TP/SL results (must accompany these numbers).**

* **Win rate is not classification accuracy.** A "TP hit" is a trade outcome (win rate); the
  model's resolved TP-vs-SL accuracy here is only ~27% â€” i.e. its argmax class is usually TIMEOUT
  and its ranking of TP vs SL is weak. Its probabilistic outcome forecasts do beat the training
  prior on Brier/log-loss (~15â€“17% lower) and show modest calibration, but that is not enough to
  pay the 1.2 bps cost.
* **No evidence of a profitable TP/SL strategy after costs.** The EV rule chose zero trades, and
  the unconditional always-long/short benchmarks lose ~1.2 bps per trade after a 1.2 bps round-trip
  cost. The absolute excursion levels (~2â€“3 bps predicted vs ~2.8â€“3.0 bps realised average MFE/MAE
  over 15 min) are barely above the cost, and the model shrinks them.
* **Severe overfitting / tiny data.** Training loss fell from 4.36 to 2.61 over 5 epochs while
  validation loss worsened from 4.10 to 7.24; early stopping kept epoch 1. 5s data is only ~30
  days, the test split is ~3 days, and results are one pair / one seed / one fixed barrier setting.
  No block-bootstrap, no multi-seed, no walk-forward folds, no spread/slippage model, no position
  sizing; results are simulated barrier outcomes on sampled anchors, not a live-trading backtest.

**Still to do (Phases 3â€“10):** statistical/ML baselines (logistic, RF/GBDT, GARCH), dynamic/ATR-based
and meta-labeled triple barriers (fixed-barrier TP/SL heads are implemented for 5s, entry is at the
anchor close, not next-open), next-candle-open execution, temperature/isotonic/conformal calibration,
ablation and single-timeframe comparisons, purged walk-forward folds and multi-seed/multi-pair studies,
the trade planner (entries, sizing, partial TPs, trailing stops), realistic cost-aware backtests and
sensitivity grids, and the manuscript. Longer 5s/10s/30s history (re-download 1s with an earlier
`--from`) is the single biggest data limitation for the 5s hypothesis.

## 5b. Run-script behaviour (important, code-verified)

The three root scripts are click-to-run entry points, but their built-in defaults are not the same
as the YAML files named in older notes:

| script | default config / checkpoint | effect |
|---|---|---|
| `step1_download_data.py` | pairs from `mtf_default.yaml`; base streams 1s/1m/1h; `--pairs`, `--force` | downloads base streams, rebuilds **all nine** derived intervals (`5s 10s 30s 5m 10m 15m 30m 4h 1d`) with `force=True`, then exits with an error if any of the 9 interval parquets is missing for any pair |
| `step2_train_validate.py` | `configs/mtf_1m_multi.yaml` (pooled 8 pairs, 1m, d_model 64, 2 layers, expert hidden 64, 20 epochs, 2M samples/epoch, binary SELL/BUY, Â±12 bps TP/SL as down-weighted auxiliary heads 0.2/0.02), written to `configs/mtf_1m_multi` paths in that YAML | applies a block of **hardcoded Python constants** (`PAIRS`, `TIMEFRAME`, `INPUT_CANDLES`, `OUTPUT_CANDLES`, model sizes, loss weights, `TP_BPS/SL_BPS`, â€¦) on top of the loaded YAML via `_apply_top_settings`, so the effective config can differ from the YAML. `--config`, `--pair`, `--pairs`, `--epochs`, `--samples-per-epoch`, `--eval-samples`, `--set` override only specific things. Checkpoints land in `checkpoints/mtf_1m_multi/`. |
| `step3_test.py` | `checkpoints/mtf_1m_multi/best.pt` â†’ `artifacts/mtf/test` (defaults from checkpoint/pairs) | prints only "samples used" and "overall accuracy"; writes full metrics + a `verdict` (point/interval/direction/trade labels) to `results.json`. `--checkpoint`, `--pairs`, `--test-samples`, `--batch-size`, `--seed` override. |
| `mtf_5s` run | obtained by `step2_train_validate.py --config configs/mtf_5s.yaml` (after editing its constants if you want 5s) and `step3_test.py --checkpoint checkpoints/mtf_5s/best.pt` | 5s triple-barrier config: 5s/10s/30s/1m/5m/15m, TP/SL Â±4 bps over 180Ã—5s (15 min), cost 1.2 bps, direction horizon 60 (5 min), 12 epochs, 16k/epoch, eval 4096, test 8192, baselines 65536, embargo 0.5 d |

`mtf_1m_multi.yaml` / `mtf_1m_l60.yaml` are the 1m pooled / single-pair configs; `mtf_5s_l64.yaml`
is a 5s variant. `configs/mtf_default.yaml` is the base config merged by every MTF config load
(`mtf.config.load_mtf_config`), with `embargo_days: 2.0` and `direction_horizon: 12` (1m).

## 6. Notes for the paper / known caveats

- **Dukascopy history.** 1h goes back to 2003 (~146k bars/pair). 1m covers 2021-01-01 .. 2026-12-18
  (~2.2M bars/pair), so the 5m/10m/15m/30m derived intervals have ~5 years of history (build them
  with `scripts\build_bars.py --intervals 5m 10m 15m 30m --force` after the 1m download); 1s covers
  the last 30 days (~1M bars/pair) for 5s/10s/30s. Re-run `download_dukascopy.py` with an earlier
  `--from` to lengthen any base stream; everything downstream is unchanged. The 1d interval is
  resampled from 1h candles on UTC-day boundaries (00:00 UTC) and includes the Sunday-evening
  session in the Monday candle, as is standard in FX.
- **5s history.** The 1s base stream covers only ~30 days (`2026-11-19 .. 2026-12-18`, ~1M bars/pair),
  so the 5s/10s/30s derived bars and the 5s TP/SL model see only ~30 calendar days (~21 train days).
  The 5s results above are therefore a pipeline/signal check, not a robust multi-regime study.
- **Fixed-barrier TP/SL labels.** `mtf/trade.py` simulates fixed percentage barriers on future
  candle high/low with a conservative same-candle SL-first tie rule; intrabar path is unknown at 5s
  resolution, timeout exits use the horizon close, and the EV decision rule assumes zero gross P&L
  on timeouts (the P&L simulation uses the actual timeout return). Costs are a flat 1.2 bps
  round-trip; no spread, slippage, swap or market impact.
- **Bid prices only.** Dukascopy data is the bid side by default (`dukascopy_price_type: bid`);
  use `--price-type ask` for ask-side parquet. No spread is embedded in prices; the backtest
  charges a flat bps cost per leg. No slippage, swap/financing, or market impact.
- **Costs.** 0.6 bps per leg by default; short-horizon (sub-minute to minutes) block strategies
  turn over very often, so costs dominate even when gross Sharpe is positive â€” see the cost
  sensitivity grid in `results.json`.
- **Test splits.** Classification/forecast splits are chronological 70/15/15 with a purge gap of
  `window + horizon + gap_bars` rows (plus the config `gap_bars`, default 0). MTF splits are
  chronological 70/15/15 with an embargo applied in **time** (`embargo_days`, default 2.0 in
  `mtf_default.yaml`, 0.5 in `mtf_5s.yaml`) to the last decision timestamp before each split, and
  anchors require the full lookback and label horizon inside their split. A fixed non-overlapping
  subset (stride = `max(direction_horizon, trade_horizon)`) is reported alongside the sampled
  subset. Single target pair (EURUSD) and single seed by default; MTF pooled runs use multiple pairs.
  Walk-forward folds, multiple seeds/pairs and Diebold-Mariano or Hansen SPA tests are the natural
  next step for the paper.
- **MTF evaluation sampling.** MTF test/metrics use deterministic random-without-replacement anchor
  subsets (default `mtf.train.test_samples` 8192; validation `eval_samples` 4096) from the chronological
  splits, not the full split. `step3_test.py` defaults to `--test-samples` from config (8192) and seed
  `research.seed + 202`.
- **Price-only forecasts.** The 100-step output is a deterministic path of log returns; it carries
  no uncertainty estimate. Quantile/intervals heads or sampling-based fan charts are a possible
  extension.
- **LSTM/GRU on this stack.** cuDNN RNN teardown crashes on Windows with torch 2.16+cu132, so
  training disables cuDNN for `lstm`/`gru` (native CUDA kernels, still GPU-only, stable).
- **Reproducibility.** Seeds set for Python/NumPy/PyTorch/cuDNN; the exact config is copied into
  each run directory; `results.json` contains config, data summary, metrics and sensitivities.

## 7. PyCharm

- **Interpreter:** `File > Settings > Project > Python Interpreter > Add > Existing` ->
  `D:\Thesis\FX Trading\.venv\Scripts\python.exe`. Optionally mark `src` as *Sources Root*.
- **Run configurations** (Run > Edit Configurations > `+` > Python). Working directory for all:
  `D:\Thesis\FX Trading`.

  | name | script | parameters |
  |---|---|---|
  | verify env | `scripts\verify_env.py` | (none) |
  | **MTF click-run 1/3** | `step1_download_data.py` | (none; downloads missing base streams + rebuilds derived bars, checks files) |
  | **MTF click-run 1/3** | `step1_download_data.py` | (none; downloads missing base streams 1s/1m/1h + rebuilds all nine derived bars, checks files) |
  | **MTF click-run 2/3** | `step2_train_validate.py` | (none; **defaults to the pooled multi-pair 1m run**, `configs/mtf_1m_multi.yaml`, checkpoints in `checkpoints/mtf_1m_multi/`). For 5s: `--config configs/mtf_5s.yaml` (and edit its hardcoded constants if you need the 5s sizes) |
  | **MTF click-run 3/3** | `step3_test.py` | (none; loads `checkpoints/mtf_1m_multi/best.pt`, writes `artifacts/mtf/test/results.json`). For 5s: `--checkpoint checkpoints/mtf_5s/best.pt` |
  | download Dukascopy 1m | `scripts\download_dukascopy.py` | `--interval 1m --from 2021-01-01` |
  | download Dukascopy 1s | `scripts\download_dukascopy.py` | `--interval 1s --from 2026-11-19` |
  | build derived bars | `scripts\build_bars.py` | (none) |
  | forecast train (example) | `scripts\train_forecast.py` | `--config configs\forecast_transformer.yaml --set data.interval=1h --run-name forecast_transformer_1h --overwrite` |
  | predict next 100 | `scripts\predict_next.py` | `--checkpoint artifacts\forecast_transformer_1h\best.pt` |
  | classify train (example) | `scripts\train.py` | `--config configs\transformer_1h.yaml --run-name transformer_1h --overwrite` |
  | MTF Phase 1-2 tests | `-m unittest` (module mode) | `discover -s tests -v` |
  | prepare MTF dataset | `scripts\prepare_mtf.py` | `--pairs EURUSD --timeframes 1m 5m 15m 1h 4h 1d --anchor 1m` |

- For the full forecasting sweep from PowerShell: `.\scripts\run_forecast.ps1 -Overwrite`
  (add `-Intervals 1h 4h 1d -Models transformer` to narrow it).
- Caches/temp are already redirected inside Python (`fxtrade.env`), so PyCharm runs do not touch
  C: even without `activate.ps1`. To move PyCharm's own caches to D:, edit
  `%APPDATA%\JetBrains\<PyCharm>\idea.properties` and point `idea.system.path` / `idea.log.path`
  to `D:\Thesis\FX Trading\.cache\pycharm\...`.
