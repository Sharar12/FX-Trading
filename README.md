# FX Trading — GPU-only research pipeline

- **Code (GitHub):** [Sharar12/FX-Trading](https://github.com/Sharar12/FX-Trading) (this repo)
- **Checkpoints & artifacts (Hugging Face):** [qaz1029/FX-Trading](https://huggingface.co/qaz1029/FX-Trading) — trained `checkpoints/` + evaluation `artifacts/` mirroring this repo's local folders (code is not duplicated there; see the HF model card for download examples)
- **License:** MIT — see [LICENSE](LICENSE)
- **Stack:** Python 3.12 · PyTorch 2.16 (CUDA 13.2) · GPU-only (CUDA required, no CPU fallback)

From-scratch deep learning for FX forecasting, built as a research pipeline for a thesis paper.
Everything (interpreter, packages, caches, temp files, data, checkpoints, logs, plots) lives
inside this folder; all numerical work (features, training, evaluation, backtest) runs on the
CUDA GPU with no CPU fallback.

> **Binary decision (current code):** the direction/trade decision is exactly two-sided —
> **BUY** or **SELL**. There is no HOLD class, dead zone, or abstention: BUY when
> `EV_long >= EV_short`, otherwise SELL, and negative selected EV is reported, not suppressed.
> Two older result files (`artifacts/mtf/test/results.json`, `artifacts/mtf_5s/test/results.json`)
> come from earlier 3-class (SELL/HOLD/BUY) runs and are labelled **historical** below.
> Triple-barrier outcome classes (`SL_FIRST`, `TIMEOUT`, `TP_FIRST`) for LONG and SHORT are a
> separate auxiliary head and are unchanged.

Three workflows live here:

1. **Direction classification** (next bar up/down) — `scripts/train.py`
2. **Multi-horizon candle forecasting** — predict the **next 100 candles** at any interval
   (`5s, 10s, 30s, 1m, 5m, 10m, 15m, 30m, 1h, 4h, 1d`) as a path of 100 per-candle log
   returns — `scripts/train_forecast.py`
3. **Multi-timeframe research platform** — a custom `MultiTimeframeTransformer` with quantile,
   binary-direction and optional triple-barrier TP/SL heads, run end-to-end by three root-level
   click-to-run scripts: `step1_download_data.py` → `step2_train_validate.py` → `step3_test.py`.
   Step 2 **defaults to the pooled multi-pair 1m config** (`configs/mtf_1m_multi.yaml`, 8 pairs,
   2048×1m input → 60×1m horizon, binary SELL/BUY, ±12 bps auxiliary TP/SL heads). See §5.

## What the code implements

- `src/fxtrade/mtf/model.py` — `MultiTimeframeTransformer`: per-timeframe patch tokenizer
  (32 patches/TF), pre-LN cross-TF Transformer encoder, mean + per-TF pooled representations,
  7 learned pattern-expert MLPs (identical architecture, no hardcoded indicator identities)
  with a learned softmax gate, per-TF per-horizon sorted P10/P50/P90 quantile heads, a binary
  SELL/BUY direction head, and an optional trade head (`(B,2,3)` LONG/SHORT outcome logits +
  softplus `(B,2,2)` TP/SL excursion distances). Optional pair embeddings (`n_pairs > 1`) and
  4-dim causal UTC session features. Heads initialise near zero so training starts at the
  zero-forecast baseline. Checkpoints store `model_kwargs` so `step3_test.py` rebuilds the
  exact architecture.
- `src/fxtrade/mtf/labels.py` / `decision.py` — forward cumulative log returns (bps), binary
  SELL/BUY labels (sign of the forward return; no HOLD, no dead zone), and the BUY/SELL policy
  helpers (`select_direction_action`, `direction_from_logits`).
- `src/fxtrade/mtf/trade.py` — `triple_barrier_outcomes`: CUDA-only, entry = as-of close, scans
  `asof+1 .. asof+H`; LONG/SHORT brackets with fixed TP/SL (bps of entry price), conservative
  same-candle **SL-first** tie rule, TIMEOUT at horizon close; returns gross bps plus
  MFE/MAE excursion targets. `trade_settings` validates/enables the head (off by default).
- `src/fxtrade/mtf/evaluation.py` — losses (pinball + direction CE + gate-entropy penalty,
  optional trade CE + Smooth-L1 levels) and GPU metrics: direction accuracy / balanced
  accuracy / macro-F1 / ROC-AUC / Brier / log-loss / ECE, quantile coverage and pinball skill
  vs all-zero and vs training-set climatology baselines, trade-head accuracy (incl.
  resolved TP-vs-SL), excursion MAE vs mean baseline, and the simulated EV policy after cost
  with always-long / always-short / always-on baselines. All baselines are estimated from
  **training labels only**.
- `src/fxtrade/mtf/dataset.py` + `store.py` — GPU feature stores, point-in-time as-of alignment
  (a candle is usable only after it completes), train-only normalisation, chronological
  70/15/15 splits with embargo, non-overlapping stride subsets, pair-id/session conditioning.
  Labels/validity masks attach on GPU in `sample_anchors` / `gather_batch`.
- `src/fxtrade/mtf/train.py` — `train_mtf`: AdamW + warmup/cosine, bf16 autocast, grad clip,
  per-epoch validation on a fixed subset, early stopping (patience 4), best/last checkpoints,
  OOM batch halving, non-finite batch skipping; writes `history.csv` / `metrics.jsonl` /
  `summary.json`.
- Classification track — `src/fxtrade/features/builder.py` (49 causal GPU features),
  `src/fxtrade/models/` (`logit, mlp, lstm, gru, tcn, transformer`), `src/fxtrade/train.py`
  (BCE, AdamW + warmup/cosine, bf16, early stopping, best-checkpoint reload),
  `src/fxtrade/metrics.py` (ROC-AUC, Brier, log-loss, turnover-cost backtest, 0.6 bps/leg).
- Forecasting track — `src/fxtrade/forecast/` (`logit/mlp/lstm/gru/tcn/transformer` → `(B,100)`
  paths, per-step RMSE/MAE/skill/direction, cumulative correlation at 1/5/10/20/50/100,
  non-overlapping block backtests with cost/threshold sensitivity grids).
- Data layer — `src/fxtrade/data/` (`cleaning.py` OHLCV validation/audit, `ingestion.py`
  parquet + provenance/SHA-256, `synchronization.py` as-of alignment, `dataset.py`,
  `download.py`, `paths.py`) and `src/fxtrade/features/` (`ohlcv.py` primary 11-feature block;
  `indicators.py` causal primitives; the legacy 73-feature indicator blocks
  `technical/price_action/market_structure/volatility.py` are optional; `feature_pipeline.py`
  assembles `(T,F)` tensors per timeframe on CUDA).

## Repository layout

```
FX Trading/
├── activate.ps1                  # dot-source: env vars -> project caches, activates .venv, sets PYTHONPATH
├── setup_env.ps1                 # one-shot bootstrap (Python 3.12 in .\.python, venv, torch cu132, deps, dukascopy-node)
├── requirements.txt              # numpy, pandas, pyarrow, scipy, scikit-learn, matplotlib, tqdm, pyyaml (torch installed separately)
├── step1_download_data.py        # click-run 1/3: Dukascopy download (1s/1m/1h) + derived bars + file check
├── step2_train_validate.py       # click-run 2/3: MTF train/val (defaults: pooled 8-pair 1m; constants at top of file override YAML)
├── step3_test.py                 # click-run 3/3: held-out test eval -> results.json + verdict (defaults: checkpoints/mtf_1m_multi/best.pt)
├── configs/
│   ├── default.yaml              # classification base config
│   ├── forecast_default.yaml     # next-H-candles forecasting base config (H=100)
│   ├── mtf_default.yaml          # 1m six-timeframe research base config (trade head off)
│   ├── mtf_1m_multi.yaml         # pooled 8-pair 1m (step2/step3 defaults; d_model 64, binary, ±12 bps TP/SL)
│   ├── mtf_1m_l60.yaml           # single-pair EURUSD 1m, 60-candle direction experiment
│   ├── mtf_5s.yaml               # 5s ladder TP/SL config (±4 bps over 180×5s, trade head on)
│   ├── mtf_5s_l64.yaml           # 5s variant (d_model 64)
│   ├── {logit,mlp,lstm,tcn,transformer}_1h{,_dukascopy}.yaml
│   └── forecast_{logit,mlp,lstm,tcn,transformer}.yaml
├── src/fxtrade/
│   ├── env.py                    # project-local paths, cache redirection, CUDA-only guards, seeding
│   ├── config.py                 # YAML config + dotted CLI overrides
│   ├── train.py / metrics.py / plots.py          # classification loop, GPU metrics, plots
│   ├── data/                     # cleaning, ingestion, synchronization, dataset, download, paths
│   ├── features/                 # builder (49 feat), ohlcv (11), indicators, legacy blocks, pipeline
│   ├── models/                   # classification models
│   ├── mtf/                      # store, dataset, config, labels, decision, trade, model, evaluation, train
│   └── forecast/                 # bars, dataset, models, metrics, plots, train
├── scripts/                      # verify_env, downloads, build_bars, train, train_forecast,
│                                 # predict_next, compare_*, prepare_mtf, run_*.ps1 runners
├── tests/                        # GPU tests: test_mtf_model.py, test_mtf.py, test_mtf_multi.py,
│                                 # test_indicators.py, test_cleaning_sync.py
├── paper/                        # literature_review.md, references.bib, research_protocol.md
├── tools/dukascopy-node/         # local npm install of dukascopy-node@1.52.0 (inside the project)
├── data/raw/{dukascopy,yahoo}/   # OHLCV parquet per pair/interval (git-ignored, not on GitHub)
├── artifacts/<run>/              # results.json, history, plots, predictions (mirrored on Hugging Face)
└── checkpoints/<run>/            # best.pt / last.pt (mirrored on Hugging Face)
```

## 1. Environment

Verified stack (installed by `setup_env.ps1`):

| Component | Version / location |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 11.9 GiB, `sm_120` |
| Python | 3.12.13, managed install in `.\.python` |
| Virtualenv | `.\.venv` (interpreter: `D:\Thesis\FX Trading\.venv\Scripts\python.exe`) |
| PyTorch | `2.16.0+cu132` (CUDA 13.2 build, from `https://download.pytorch.org/whl/cu132`) |
| Libraries | numpy 2.5, pandas 3.1, pyarrow 26, scipy 1.18, scikit-learn 1.10, matplotlib 3.11, pyyaml |
| Node.js | v24.13.0 on D: (`D:\Apps\Node.js`), used only for `dukascopy-node` downloads |
| dukascopy-node | 1.52.0 under `tools\dukascopy-node` (caches inside the project) |

**New shell:**

```powershell
cd "D:\Thesis\FX Trading"
. .\activate.ps1
python scripts\verify_env.py
```

**Recreate from zero:** `.\setup_env.ps1`. **GPU-only policy:** `env.require_cuda()` raises if
CUDA is unavailable; no CPU fallback exists in training/evaluation/backtest (only I/O, scalar
logging and matplotlib rendering touch the host).

```powershell
# MTF unit + integration tests (GPU required)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 2. Data

Two interchangeable sources, same parquet schema
`timestamp (UTC, tz-naive), open, high, low, close, volume` (data itself is git-ignored and
is **not** published; download it locally with the commands below).

### 2a. Dukascopy (default for forecasting and MTF tracks)

Free historical FX data via the `dukascopy-node` CLI. `scripts/download_dukascopy.py` converts
its CSVs to parquet in `data/raw/dukascopy/<interval>/<PAIR>.parquet`.

- Pairs: `EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD, EURGBP` (bid, with volume)
- Base streams: `1h` from 2003-05-01 (~23 years), `1m` from 2021-01-01 (~5 years),
  `1s` from 2026-11-19 (~30 days)
- Derived locally by `scripts/build_bars.py` (UTC epoch-aligned): `5s, 10s, 30s` ← `1s`;
  `5m, 10m, 15m, 30m` ← `1m`; `4h, 1d` ← `1h`

```powershell
python scripts\download_dukascopy.py --interval 1m --from 2021-01-01 --force
python scripts\build_bars.py
```

### 2b. Yahoo Finance (classification baseline)

`scripts/download_data.py` (no API key) → `data/raw/yahoo/<interval>/<PAIR>.parquet`
(`1h`: last 730 days; `1d`: from 2010-01-01).

```powershell
python scripts\download_data.py --interval both
```

## 3. Classification pipeline (`scripts/train.py`)

49 causal GPU features (target-pair returns/vol/RSI/MACD/Bollinger/range/body/CLV/momentum,
4 per other pair, 5 time features), chronological 70/15/15 splits with embargo, train-only
z-score (clipped ±8), window 96, models `logit/mlp/lstm/tcn/transformer` trained with BCE.
Backtest: long if `p_up > 0.5 + threshold`, short if `< 0.5 − threshold`, 0.6 bps per leg,
with cost/threshold sensitivity grids.

```powershell
python scripts\train.py --config configs\transformer_1h.yaml --run-name transformer_1h
.\scripts\run_experiments.ps1 -SkipDownload -Overwrite
```

**Results (Yahoo 1h, seed 1337, test 2026-07-30…2026-12-18, from `artifacts/summary.md`):**

| run | params | best epoch | test acc | AUC | net Sharpe | ann. return | max DD |
|---|---:|---:|---:|---:|---:|---:|---:|
| logit_1h | 50 | 27 | 0.5192 | 0.5216 | −2.65 | −0.141 | −0.064 |
| mlp_1h | 23,041 | 1 | 0.5182 | 0.5205 | −4.73 | −0.236 | −0.093 |
| lstm_1h | 270,977 | 4 | 0.5330 | 0.5270 | −1.36 | −0.076 | −0.042 |
| tcn_1h | 403,073 | 3 | 0.4984 | 0.5223 | −4.82 | −0.240 | −0.097 |
| transformer_1h | 416,513 | 4 | 0.5279 | **0.5322** | **+0.39** | **+0.020** | −0.024 |

## 4. Multi-horizon forecasting — next 100 candles (`scripts/train_forecast.py`)

For a 96-candle context (49 features, all 8 pairs) the model outputs 100 per-candle log
returns (bps) for the target pair, `pred[t,j] ≈ 1e4·log(close[t+1+j]/close[t+j])`; cumulative
sums give k-candle forecasts. Models: `logit/mlp/lstm/tcn/transformer` (the transformer adds
100 learned future-step decoder queries). Loss: Smooth-L1 over all 100 steps. Evaluation:
per-step RMSE/skill vs zero forecast, directional accuracy, cumulative correlation at
1/5/10/20/50/100, and non-overlapping block backtests.

```powershell
python scripts\train_forecast.py --config configs\forecast_transformer.yaml --set data.interval=1h --run-name forecast_transformer_1h
.\scripts\run_forecast.ps1 -Overwrite          # all models × all intervals
python scripts\predict_next.py --checkpoint artifacts\forecast_transformer_1h\best.pt
python scripts\compare_forecasts.py            # -> artifacts/forecast_summary.{csv,md}
```

**Results (EURUSD, seed 1337, `artifacts/forecast_summary.md`):** across the sweep
(5s…1d × 5 models) skill ≈ 0 and direction accuracy ≈ 50% — the 100-step path is essentially
unpredictable at this sample size; treat the sweep as an infrastructure check, not edge.
Per-run `results.json`, `test_forecasts.npz` and plots are in `artifacts/forecast_<model>_<interval>/`
(and mirrored on Hugging Face).

## 5. Multi-timeframe platform (`step1 → step2 → step3`)

MTF configs (all merge underneath `configs/mtf_default.yaml`):

| config | anchor / timeframes | lookbacks | direction horizon | trade head |
|---|---|---|---|---|
| `mtf_default.yaml` | 1m / `1m,5m,15m,1h,4h,1d` | 2048/1024/512/512/256/128 | 12×1m | off |
| `mtf_1m_multi.yaml` | 1m / `1m` only, 8 pooled pairs | 2048 | 60×1m | on, ±12 bps / 60×1m, cost 1.2 bps, weights 0.2/0.02 |
| `mtf_1m_l60.yaml` | 1m / `1m`, EURUSD | — | 60×1m | on, ±12 bps |
| `mtf_5s.yaml` | 5s / `5s,10s,30s,1m,5m,15m` | 2048/1024/512/512/256/128 | 60×5s | on, ±4 bps / 180×5s, cost 1.2 bps |
| `mtf_5s_l64.yaml` | 5s variant, `d_model=64` | — | 60×5s | on |

Primary input in every MTF config: `feature_blocks: [ohlcv]` (11 causal OHLCV features/TF).
Splits are chronological 70/15/15 per pair with embargo (2 days in `mtf_default.yaml`,
0.5 days in the multi/5s configs); normalisation uses training rows only.

### Click-to-run defaults (PyCharm: open file → Run; working directory = project root)

| step | script | defaults / behaviour | outputs |
|---|---|---|---|
| 1 | `step1_download_data.py` | Downloads base streams (`1s` from 2026-11-19, `1m` from 2021-01-01, `1h` from 2003-05-01) for the pairs in `mtf_default.yaml` (existing files skipped; `--force` re-downloads, ~30 min), rebuilds derived intervals `5s,10s,30s,5m,10m,15m,30m,4h,1d` (`force=True`), verifies all files for both the 5s and 1m ladders exist | `data/raw/dukascopy/<interval>/<PAIR>.parquet` |
| 2 | `step2_train_validate.py` | Defaults to **`configs/mtf_1m_multi.yaml`**, then **overwrites the YAML with the editable constants at the top of the file** (8 pairs, 1m only, 2048 in → 60 out, `d_model=64`, 2 layers, batch 16384, 20 epochs, 2,000,000 samples/epoch, eval 500,000, lr 1e-4, direction-focused loss weights pinball 0.1 / direction 3.0 / trade 0.2 / level 0.02). Edit those constants (or pass `--pairs/--epochs/--samples-per-epoch/--eval-samples/--set`) to change the run — note `--set` values for keys covered by the constants are overwritten by them. For the 5s track use `--config configs/mtf_5s.yaml` and retune the constants accordingly | `checkpoints/mtf_1m_multi/{best,last}.pt`, `artifacts/mtf_1m_multi/train_val/{config.yaml,history.csv,metrics.jsonl,summary.json}` |
| 3 | `step3_test.py` | Loads **`checkpoints/mtf_1m_multi/best.pt`** by default, rebuilds the exact architecture/dataset from the checkpoint, evaluates the untouched chronological test split (1,000,000 pooled anchors sampled for the multi-pair config), prints sample count + overall direction accuracy, and writes full metrics (baselines, per-pair direction, non-overlapping stride-60 subset, trade simulation, verdict) to JSON | `artifacts/mtf_1m_multi/test/results.json` |

```powershell
python step1_download_data.py
python step2_train_validate.py                      # pooled 8-pair 1m (defaults above)
python step3_test.py                                # -> artifacts/mtf_1m_multi/test/results.json
python step2_train_validate.py --config configs/mtf_5s.yaml   # 5s track (see constants note above)
python step3_test.py --checkpoint checkpoints/mtf_5s/best.pt
```

### Current MTF result — pooled multi-pair 1m (binary SELL/BUY)

From `artifacts/mtf_1m_multi/test/results.json` (8 pairs, `d_model=64`, 173,066 parameters,
best checkpoint epoch 20; 1,000,000 anchors evaluated = 37.7% of the 2,653,259-anchor pooled
test split; direction n = 999,821):

| metric | value |
|---|---:|
| Direction accuracy (SELL/BUY) | 51.84% (train-majority baseline 50.08%) |
| Balanced accuracy / macro-F1 | 51.87% / 50.15% |
| ROC-AUC | 0.5355 |
| Pinball skill vs climatology / vs all-zero | +6.56% / (see results.json) |
| Median-RMSE skill vs no-change | +0.05% (no material point-forecast skill) |
| TP/SL policy (±12 bps, 60×1m, 1.2 bps cost) | −1.096 bps/trade over 999,821 simulated trades — **no edge after costs** |

### Historical MTF results (earlier 3-class runs — kept for provenance, not current behaviour)

- **`mtf` (EURUSD, 6 TFs, epoch 1, 8,192 test anchors):** accuracy 45.39% vs 41.78%
  train-majority, balanced accuracy 39.08%, pinball skill vs climatology +2.68%. The old
  direction head was 3-class SELL/HOLD/BUY with a ±1.2 bps dead zone. Details:
  `artifacts/mtf/test/results.json`.
- **`mtf_5s` (EURUSD, 5s ladder, epoch 1, 8,192 test anchors):** pinball skill vs climatology
  +3.7%, median RMSE ≈ no-change; the ±4 bps TP/SL EV rule selected **0 trades** after the
  1.2 bps cost (always-long/short ≈ −1.2 bps/trade). Details: `artifacts/mtf_5s/test/results.json`.
- **`mtf_1m_l60` (EURUSD, binary):** test accuracy 51.06% vs 52.31% majority baseline,
  TP/SL rule selected 0 trades. Details: `artifacts/mtf_1m_l60/test/results.json`.

### Honest interpretation

These are working research baselines, **not** evidence of forecast skill or profitability:
point forecasts sit at the no-change baseline, direction accuracy is only marginally above
majority/prior baselines, and the simulated TP/SL rules are loss-making after costs in the
current pooled run (and selected no trades in the 5s/1m_l60 runs). Results are single-seed,
sampled chronological-split evaluations without block-bootstrap / walk-forward replication,
spread/slippage modelling, or position sizing — simulated barrier outcomes, not live trading.

## 6. GitHub & Hugging Face sync

| Location | Contents |
|---|---|
| GitHub — [Sharar12/FX-Trading](https://github.com/Sharar12/FX-Trading) | Code, configs, scripts, tests, paper docs, this README, `.gitignore`. Data, artifacts and checkpoints are git-ignored. |
| Hugging Face — [qaz1029/FX-Trading](https://huggingface.co/qaz1029/FX-Trading) | `checkpoints/` (mtf, mtf_1m_l60, mtf_1m_multi, mtf_5s, mtf_5s_l64, _val_exp) and `artifacts/` (all classification, forecasting and MTF runs + summary tables/logs) mirroring the local folders, plus a model-card README recording the synced GitHub commit. Code is not duplicated there. |

Download artifacts from Hugging Face:

```python
from huggingface_hub import snapshot_download

snapshot_download(repo_id="qaz1029/FX-Trading", allow_patterns="checkpoints/**", local_dir=".")
```

Then evaluate on a CUDA GPU from the project root: `python step3_test.py --checkpoint checkpoints/mtf_1m_multi/best.pt`.

## 7. Paper documents

- `paper/literature_review.md` — literature review, gaps, hypotheses H1–H7
- `paper/references.bib` — BibTeX for every cited work
- `paper/research_protocol.md` — data limitations, point-in-time alignment, feature and
  triple-barrier/calibration/MoE formulations, evaluation protocol, phase roadmap

## Disclaimer

Academic research code only. Nothing here is financial or trading advice, and no result in
this repository should be read as evidence of a profitable strategy.
