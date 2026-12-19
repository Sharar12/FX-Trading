# Research Protocol and Technical Design (Phases 1â€“3: Foundations and First End-to-End Pipeline)

**Working title:** *Multi-Timeframe Forex Forecasting and Probabilistic Trade Decision-Making Using a Hybrid Mixture-of-Experts Deep Learning Architecture*

**Document purpose:** record the research questions, mathematical definitions, data-availability constraints, architecture blueprint, experimental protocol and phase status. The original Phase 1â€“2 design sections (Â§1â€“Â§10, Â§12) were written *before* any model results existed; the first dated baseline results from the simplified end-to-end pipeline are recorded separately in Â§11.1 and are baseline pipeline checks, not evidence of forecast skill or profitability. Untested items are labelled as such. Note on the run scripts: the three root scripts (`step1`â€“`step3`) were later wired to the pooled multi-pair 1m experiments and the 5s triple-barrier track; their actual defaults (and the fact that `step2_train_validate.py` overrides the YAML with its own hardcoded constants) are documented in README Â§5 and in each phase row below.

---

## 1. Research questions and hypotheses

| RQ | Question | Hypothesis / planned test |
|---|---|---|
| RQ1 | Can a multi-timeframe Transformer learn useful relationships between 1m, 5m, 15m, 1h, 4h and 1d charts? | H1/H2: cross-timeframe fusion improves calibrated out-of-sample skill over single-timeframe and non-attention baselines; ablation removes cross-TF attention. |
| RQ2 | Do specialist experts from different methodologies improve prediction when combined? | H3: methodology-diverse experts (technical, price action, trend/momentum, mean reversion, volatility, statistical/ML, regime) have imperfectly correlated errors; learned gating over out-of-fold predictions beats the best member and simple averaging. |
| RQ3 | Can a trainable meta-learner dynamically weight experts by market conditions? | H3: context-dependent gating outperforms static weights, with load-balancing/entropy diagnostics to detect gate collapse. |
| RQ4 | Do probabilistic forecasts improve BUY/SELL/HOLD decisions over ordinary directional prediction? | H4: triple-barrier labels + calibrated probabilities improve Brier/NLL and net risk-adjusted returns relative to direction-only labels. |
| RQ5 | Can the system estimate entry, SL and multiple TP targets? | H5: validation-selected ATR/structure-based trade plan improves net Sharpe/drawdown vs fixed barriers and constant sizing. |
| RQ6 | Does the ensemble beat individual experts and conventional strategies on unseen data? | H1â€“H5 evaluated once on the held-out test period after validation; baselines include buy-and-hold/passive exposure, EMA crossover, RSI, ATR breakout, logistic regression, RF/GBDT, single-TF models, individual deep models and full ensemble. |
| RQ7 | How do costs, slippage and volatility affect profitability? | H6: cost/threshold sensitivity grids, net vs gross Sharpe, regime-conditional performance, break-even cost analysis. |

**Evaluation-validity hypothesis (H7):** after chronological splits, embargo/purging, candidate-comparison corrections and realistic costs, any surviving edge will be materially smaller than naive single-split backtests; negative results are informative and will be reported.

---

## 2. Data inventory and limitations

Project-local data root: `data/raw/dukascopy/<interval>/<PAIR>.parquet` (schema: `timestamp, open, high, low, close, volume`; UTC tz-naive; `bid` price type). Derived intervals are deterministic OHLCV resamples of base streams (`scripts/build_bars.py`).

| Role | Intervals | Base stream | Current coverage (design target) | Notes |
|---|---|---|---|---|
| Research timeframes | 1m, 5m, 15m, 1h, 4h, 1d | 1m (1mâ†’5m/15m), 1h (â†’4h/1d) | 1m: ~5 years `2021-01-01 .. 2026-12-18`; 1h: `2003-05-08 .. 2026-12-18`; 4h/1d derived from 1h | Six-timeframe MTF model uses this set |
| Extended forecast task | 5s, 10s, 30s, 10m, 30m | 1s (â†’5s/10s/30s), 1m (â†’10m/30m) | 1s: ~30 days `2026-11-19 .. 2026-12-18` | Reported for the earlier next-100-candle forecast task; not part of the six-timeframe MTF core |

Universe: `EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD` for the MTF research (downloaded also for `USDCHF, NZDUSD, EURGBP`). EURUSD is the Phase 1 focus pair.

**Known limitations (must be stated in the manuscript):**

1. **Price type / spread.** Only `bid` OHLC is stored; the spread is not observed historically. Backtests must use an explicit cost model (default 0.6 bps per leg; sensitivity grid `[0, 0.3, 0.6, 1.0, 1.5, 2.0]` bps per leg) and acknowledge that real spreads widen around news, rollover and thin liquidity.
2. **Volume proxy.** `volume` is Dukascopy tick volume, not consolidated traded volume; any "volume" interpretation is as an activity proxy.
3. **Daily-bar definition.** 1d bars are UTC 00:00â€“24:00 buckets resampled from hourly bars, not the conventional FX 22:00-UTC New York close. This is documented and consistent across pairs; a session-shifted sensitivity check is left for later work.
4. **Short 1s history.** 5s/10s/30s data cover only ~30 days, limiting high-frequency statistical power.
5. **Weekends / gaps / DST.** Missing buckets are not fabricated. Alignment reuses the last completed higher-timeframe candle until the next one closes; staleness age is computed. UTC everywhere avoids DST ambiguity in timestamps.
6. **No macro/event data yet.** Expert G (fundamental/macro) is optional and remains disabled until a timestamped, point-in-time macro dataset is ingested. Publication timestamps (not observation dates) must be used; no future revisions may leak.
7. **No order-book / quote data.** Models cannot use bid-ask dynamics, depth or order flow.
8. **Single vendor.** Dukascopy is the only price source; cross-vendor validation is recommended before any claim of economic significance.
9. **Soundness of bar cleaning.** `clean_ohlcv` only repairs impossible orderings and drops unusable rows; it flags extreme moves rather than deleting them by default.
10. **Overlapping labels and serial dependence.** Windows overlap and triple-barrier outcomes overlap for nearby anchors; training uses random mini-batches with early stopping on a chronological validation block, and meta-learner predictions use purged, embargoed chronological folds. Reported standard errors must account for dependence (block bootstrap / Newey-West where implemented).

---

## 3. Point-in-time alignment and leakage prevention

For timeframe \(m\) with duration \(\Delta_m\) seconds (1m = 60, 5m = 300, 15m = 900, 1h = 3600, 4h = 14400, 1d = 86400), a candle opened at UTC time \(t_i^m\) closes at

\[
a_i^m = t_i^m + \Delta_m .
\]

A decision at time \(\tau\) may use this candle **iff** \(a_i^m \le \tau\). The aligned index is

\[
\mathrm{idx}_m(\tau) = \max\{ i : a_i^m \le \tau \}
\]

(implemented on GPU with `torch.searchsorted(avail_m, tau, right=True) - 1`). The anchor timeframe \(m_0\) (default 1m) defines decision times \(\tau_j = t_j^{m_0} + \Delta_{m_0}\): a decision is made when the anchor candle has just closed. For each anchor \(\tau_j\) and timeframe \(m\), the model receives the window ending at \(\mathrm{idx}_m(\tau_j)\), i.e. features of the most recent **completed** candles. This rule is tested in `tests/test_cleaning_sync.py` and `tests/test_mtf.py`.

**Feature causality.** Feature row \(t\) is a function of bars \(\le t\) only; the feature-pipeline test mutates future bars and asserts earlier feature rows are unchanged.

**Sample validity.** An anchor is usable only if every timeframe has at least \(L_m\) completed bars (initial lookbacks: 1m 2048, 5m 1024, 15m 512, 1h 512, 4h 256, 1d 128).

**Normalisation.** For each timeframe \(m\), mean \(\mu_m\) and std \(\sigma_m\) are computed over feature rows of bars with \(a_i^m \le \tau_{\text{train-end}}\), where \(\tau_{\text{train-end}}\) is the decision time of the last training anchor. Then

\[
\hat{x}_{i,f} = \mathrm{clip}\!\left(\frac{x_{i,f}-\mu_{m,f}}{\sigma_{m,f}}, -8, 8\right), \quad
\sigma_{m,f} \leftarrow \max(\sigma_{m,f}, 10^{-8}).
\]

No validation/test row contributes to \(\mu_m,\sigma_m\).

**Chronological splits.** Fractions 70% / 15% / 15% along the anchor decision clock, with an embargo (default 2 calendar days) between trainâ†’val and valâ†’test on decision timestamps. Rows before a full lookback is available are excluded. Later phases extend this with purged/embargoed walk-forward folds; label horizons and holding periods must be shorter than the embargo or explicitly purged.

---

## 4. Feature engineering (Phase 2)

Each timeframe produces \(F=73\) causal, deterministic features assembled from four blocks (`src/fxtrade/features/feature_pipeline.py`):

| Block | Expert(s) | Dim | Content (examples) |
|---|---|---|---|
| `technical` | A | 23 | RSI(7/14/21), MACD line/hist, price vs EMA(9/21/50/200), SMA(5/20/50), Bollinger z-score/bandwidth, slow Stochastic, ADX + Â±DI, ATR%, ROC(5/10/20) |
| `price_action` | B | 15 | body/wick ratios, close-location value, relative range, doji, hammer, shooting star, bullish/bearish engulfing, 20-bar breakout up/down, false breakout up/down, 20-bar range position |
| `market_structure` | B, H | 22 | distance to prior 20/50-bar high/low in ATR units, higher-high/lower-low flags, BOS up/down, CHoCH up/down, liquidity sweeps, structure trend, trend strength/slope, EMA distance, regime flags (bull/bear/range/high-vol) |
| `volatility` | E | 13 | realised vol 12/48/240, RiskMetrics EWMA(0.94) vol, vol ratios/expansion, vol-of-vol, ATR%, Parkinson, Garman-Klass, range%, standardised return shock, negative squared-return share |

Rules are explicit and documented in each module. Warm-up rows use neutral values (no future fill). A true GARCH(1,1) maximum-likelihood baseline is planned for Phase 3 (Expert E/F comparison); the EWMA volatility is only a causal feature proxy.

Future blocks (Phase 4): mean-reversion/statistical block, cross-asset features, cross-timeframe regime context, and optional macro block.

---

## 5. Forecast targets and probabilistic heads (Phase 3+ design)

For timeframe \(m\) and anchor decision \(\tau\), let \(C_{m,k}\) be the close of the \(k\)-th candle after the decision candle (with the decision candle counted as \(k=0\)). Cumulative log return over \(h\) future candles:

\[
R_{m,h}(\tau) = \log\frac{C_{m;\tau,h}}{C_{m;\tau,0}}, \qquad h \in \{1,3,6,12,24\}.
\]

Per-timeframe heads output either distribution parameters (e.g. Student-t or Gaussian \(\mu,\sigma\)) or quantiles \(\hat{q}_\alpha\) for \(\alpha \in \{0.1,0.5,0.9\}\). Quantile training uses the pinball loss

\[
\rho_\alpha(u) = u\big(\alpha - \mathbb{1}_{u<0}\big), \qquad u = R_{m,h} - \hat{q}_{\alpha,m,h},
\]

and a Gaussian negative log-likelihood is a comparison alternative. Earlier next-100-candle forecasting work (`src/fxtrade/forecast/`) uses a closely related per-step return decomposition and remains a baseline/reference system.

---

## 6. Trade labels, BUY/SELL/HOLD probabilities and meta-learning (Phase 3/6/7)

### 6.1 Triple-barrier labels

For a decision on timeframe \(m\) at anchor \(\tau\) (after the candle closes), the trade enters at the **next candle open** \(E = O_{m,\text{next}}\) (market entry) or at a rule-defined limit; never at a price known before \(\tau\). Let the volatility scale be \(s = \mathrm{ATR}_{14}\) of the anchor candle (or EWMA volatility; both compared), with multipliers \(k_{\text{up}}, k_{\text{dn}}\) selected on validation periods. Round-trip cost in return units is \(c_{\text{rt}} = 2 c_{\text{bps}} / 10^4\) (plus optional slippage). Barriers:

\[
U = E\,\Big(1 + \max\big(c_{\text{rt}}, k_{\text{up}} s/E\big)\Big), \qquad
D = E\,\Big(1 - \max\big(c_{\text{rt}}, k_{\text{dn}} s/E\big)\Big),
\]

with a vertical barrier after \(B_m\) candles (e.g. \(B_m \in \{6,12,24\}\), validated per timeframe). Using subsequent candle highs \(H_k\) and lows \(L_k\):

\[
y = \begin{cases}
+1 & \text{if } H_k \ge U \text{ for some } k \le B_m \text{ before any } L_k \le D,\\
-1 & \text{if } L_k \le D \text{ before any } H_k \ge U,\\
0 & \text{if neither barrier is touched within } B_m \text{ candles (time-out / HOLD)}.
\end{cases}
\]

Intra-bar tie-handling is conservative (stop-loss assumed first when a single bar spans both barriers). Returns at the time barrier after costs define the outcome for expectancy calculations. All barrier and cost conventions must be frozen in the Phase 3 config and covered by unit tests before any model is trained.

### 6.2 Calibrated BUY/SELL/HOLD

Each anchor/timeframe model produces logits \(z = (z_{\text{BUY}}, z_{\text{SELL}}, z_{\text{HOLD}})\). Probabilities are

\[
p = \mathrm{softmax}(z / T_{\text{cal}}), \qquad \sum_k p_k = 1,
\]

where temperature \(T_{\text{cal}}>0\) is fitted by minimising validation negative log-likelihood. Diagnostics: reliability diagram, ECE, Brier score (multiclass), log-loss; comparison against uncalibrated, isotonic and histogram-binning alternatives. Features from experts are never allowed to see calibration/test labels.

### 6.3 Specialist experts and trainable MoE gating

For expert branches \(e_k\) (Aâ€“E, F-statistical, H-regime; G optional), each emits a representation/probability vector \(u_k(x)\). A context-dependent gate

\[
g_k(x) = \frac{\exp(w_k^\top \phi(x))}{\sum_j \exp(w_j^\top \phi(x))}, \qquad
\bar{u}(x) = \sum_k g_k(x)\, u_k(x)
\]

combines them without fixed weights. \(\phi(x)\) includes regime indicators (volatility bucket, trend/range state, session) and learned context. Training adds load-balancing and entropy regularisation to prevent gate collapse. The **meta-learner** (stacked logistic regression / shallow MLP, calibrated separately) is trained only on expert outputs generated out-of-fold on chronologically earlier, purged data; validation data is used for early stopping/calibration; test data is untouched until final evaluation. All baselines use the same information set.

---

## 7. Trade planning and risk management (Phase 8 design)

For each accepted opportunity on timeframe \(m\):

* **Entry.** Next-bar market open, or limit/stop level derived from swing structure; entry type recorded.
* **Stop loss.** From ATR multiple and/or structural invalidation (beyond swing high/low, supply/demand zone, Break-of-Structure level). Candidates are compared on validation periods, not test data.
* **Take profits.** TP1/TP2/TP3 at validation-selected multiples (e.g. 1R, 1.5R, 2R or ATR/structure levels) with partial exits; R:R computed at entry.
* **Position sizing.** Risk-based: \(\text{size} = \dfrac{\text{equity}\times \text{risk fraction}}{\text{SL distance} \times \text{value per price unit}}\), capped by maximum leverage and per-trade risk limits; volatility targeting scales exposure by forecast/realised volatility.
* **Management.** Break-even shift after TP1, optional trailing stop, time stop at \(B_m\), invalidation when structure fails or costs exceed expected edge.
* **No-trade rule.** Do not trade when calibrated expected net reward (after costs) does not exceed a validation-selected threshold or when uncertainty exceeds a limit; HOLD is a first-class action.

Every proposed trade must produce a human-readable explanation (which rules/thresholds fired, which levels, R:R, size, regime, expert agreement).

---

## 8. Evaluation protocol

* **Forecast:** MAE, RMSE, directional accuracy, pinball loss, CRPS, empirical interval coverage, reliability/calibration, skill vs zero-change/climatological baselines; per-horizon and per-timeframe.
* **Classification:** precision/recall/F1, balanced accuracy, Brier, log-loss, ECE (per class and top-label).
* **Trading:** net return after costs, Sharpe, Sortino, maximum drawdown, profit factor, win rate, average win/loss, expectancy, number of trades, turnover, exposure, hit rate; annualisation from measured bars/year; gross vs net comparison.
* **Statistical checks:** Diebold-Mariano for forecast differences; model confidence set across candidates; block bootstrap for dependent observations; deflated Sharpe ratio / PBO diagnostics for strategy selection; pre-registered primary metric and secondary metrics.
* **Walk-forward:** expanding/rolling retraining with purging and embargo; test period used once for the final reported table. Any further model selection after seeing test results must be disclosed as exploratory.

---

## 9. Architecture blueprint

```mermaid
flowchart LR
  subgraph IO["Host I/O (no numerics)"]
    RAW["Dukascopy parquet: 1m, 5m, 15m, 1h, 4h, 1d"]
    CLN["Cleaning & validation"]
    SYNC["Point-in-time as-of alignment"]
  end

  subgraph ENC["Per-timeframe GPU encoders (one per timeframe)"]
    F1["1m: 73 causal features, L=2048"]
    F2["5m: L=1024"]
    F3["15m: L=512"]
    F4["1h: L=512"]
    F5["4h: L=256"]
    F6["1d: L=128"]
    PATCH["Patch tokenizer + timeframe embedding + staleness embedding"]
    TENC["Transformer encoder (n_layers=3, d_model~128)"]
  end

  subgraph FUSE["Shared representation"]
    CFA["Cross-timeframe fusion attention (completed candles only)"]
    TRUNK["Shared market representation"]
  end

  subgraph EXP["Specialist experts + gating"]
    EA["A Technical"]
    EB["B Price action / structure"]
    EC["C Trend & momentum"]
    ED["D Mean reversion"]
    EE["E Volatility / risk"]
    EF["F Statistical / ML"]
    EH["H Regime"]
    EG["G Macro (optional, disabled without PIT data)"]
    GATE["Trainable MoE gate (softmax over experts, context-dependent)"]
  end

  subgraph HEAD["Per-timeframe multi-horizon probabilistic heads"]
    HQ["Quantiles q10/q50/q90 + mean"]
    HD["Direction & volatility"]
    HBS["HOLD / barrier-touch probabilities"]
  end

  subgraph DEC["Decision layer"]
    META["Calibrated BUY / SELL / HOLD meta-learner (OOF-trained)"]
    PLAN["Trade planner: entry, SL, TP1-3, R:R, sizing, invalidation"]
    BT["Cost-aware backtest + walk-forward evaluation"]
  end

  RAW --> CLN --> SYNC
  SYNC --> F1 & F2 & F3 & F4 & F5 & F6
  F1 & F2 & F3 & F4 & F5 & F6 --> PATCH --> TENC --> CFA --> TRUNK
  TRUNK --> EA & EB & EC & ED & EE & EF & EH & EG
  EA & EB & EC & ED & EE & EF & EH & EG --> GATE
  GATE --> HQ & HD & HBS
  HQ & HD & HBS --> META --> PLAN --> BT
```

ASCII summary: `6 raw timeframes â†’ cleaning â†’ PIT alignment â†’ 6 causal feature tensors â†’ per-TF patch tokenizer/Transformer encoder â†’ cross-TF fusion â†’ shared trunk â†’ specialist expert branches â†’ learned MoE gate â†’ per-TF multi-horizon probabilistic heads â†’ calibrated BUY/SELL/HOLD meta-learner â†’ trade planner â†’ cost-aware evaluation`.

The earlier working next-100-candle forecast models (`forecast/models.py`, e.g. `TransformerForecast` with learned future-step queries) are the reference implementation for query-based multi-step decoding; the MTF model extends that idea with per-timeframe encoders and specialist heads.

---

## 10. Feasibility on the target machine

* **Hardware:** NVIDIA RTX 5070 Ti Laptop GPU, 11.9 GiB VRAM, `sm_120`; PyTorch 2.16.0+cu132; Windows; Python 3.12.13 in project-local `.venv`; all caches/temp/data on `D:`.
* **Memory:** per-pair GPU feature stores: 1m 5y â‰ˆ 2.2M Ã— 73 Ã— 4 B â‰ˆ 0.64 GiB; 5m â‰ˆ 0.13 GiB; remaining timeframes < 0.1 GiB total. Complete 5-pair feature materialisation would be lazy/one-pair-at-a-time. Planned 10â€“30M-parameter model with batch size 64â€“256, mixed precision (bf16/fp16 autocast), gradient accumulation when needed and activation checkpointing if memory requires. Initial prototypes should stay below ~5M parameters until the data pipeline and baselines are validated.
* **Compute:** feature extraction for 1h+4h+1d on real EURUSD runs in ~2 s (including I/O) in the integration test; 1m 5-year features are the main preprocessing cost (seconds on GPU per pair) and are memory-bound.
* **Constraints:** GPU-only numerics; host CPU only for I/O, logging, plotting. Avoid `.item()` in hot loops; no CPU fallbacks. cuDNN RNN teardown bug on Windows is avoided by disabling cuDNN for recurrent baselines and using native CUDA kernels.

---

## 11. Phase plan and status

| Phase | Content | Status |
|---|---|---|
| 1 | Literature review, project setup, reproducible data ingestion, data audit | **Done (this milestone):** `paper/literature_review.md`, `references.bib`, `data/cleaning.py`, `ingestion.py`, validated raw Dukascopy data, download/build scripts |
| 2 | Cleaning, point-in-time multi-timeframe synchronization, causal GPU features, normalization, splits, tests | **Done (this milestone):** `data/synchronization.py`, `features/{indicators,technical,price_action,market_structure,volatility,feature_pipeline}.py`, `mtf/{store,dataset,config}.py`, `scripts/prepare_mtf.py`, unit + integration tests. Full six-timeframe dataset preparation (data only, no labels or model results) verified for the five focus pairs on 2026-12-19: EURUSD/GBPUSD/USDJPY/AUDUSD/USDCAD each produce 73 finite features per timeframe and ~1.54M train / ~0.33M val / ~0.33M test valid anchor rows (see `data/processed/mtf/manifest.json`). |
| 3 | Statistical/ML baselines (logistic, RF/GBDT, linear, GARCH), triple-barrier labels, evaluation harness | **Partial (2026-12-19):** GPU forward-return targets (`mtf/labels.py`), cost-aware SELL/HOLD/BUY dead-zone labels, **fixed-barrier triple-barrier TP/SL outcomes for LONG/SHORT with conservative SL-first tie rule and MFE/MAE excursion targets (`mtf/trade.py`)**, pinball + direction-CE + trade outcome-CE + excursion smooth-L1 losses and GPU metrics (`mtf/evaluation.py`), deterministic chronological split evaluation (`mtf/train.py`, `step2_train_validate.py`, `step3_test.py`). Still pending: ATR/dynamic barriers and meta-labels, next-candle-open entry, GARCH and statistical/ML baselines. |
| 4 | Specialist expert branches Aâ€“F (+H; G optional) | **Partial (2026-12-19):** seven expert MLPs (A technical, B price action/structure, C trend/momentum, D mean reversion, E volatility/risk, F statistical/ML, H regime) consuming grouped pooled features inside `MultiTimeframeTransformer`; standalone methodology-trained experts and Expert G (macro) not yet implemented. |
| 5 | Custom multi-timeframe Transformer + ablations | **Partial (2026-12-19):** `MultiTimeframeTransformer` implemented (2,314,329 params with the trade head; 2,296,140 with quantile+direction only; per-TF patch tokenizer 32 patches/TF â†’ 192 joint tokens, 3 cross-TF encoder layers, d_model 128, 4 heads, 7 experts with learned softmax gate; gradients flow to patches, experts and gate). Optional pair embeddings (`n_pairs > 1`) and 4-dim causal UTC session conditioning exist but are off by default; the step2 pooled run enables them. Ablation/single-TF comparisons pending. |
| 6 | Trainable MoE + out-of-fold meta-learner | **Partial (2026-12-19):** trainable context-dependent softmax gate over the seven experts (with entropy/load diagnostic and gate-collapse penalty) implemented; out-of-fold meta-learner not yet implemented. |
| 7 | Probabilistic heads, quantile/conformal calibration | **Partial (2026-12-19):** per-TF P10/P50/P90 quantile heads for horizons `[1,3,6,12,24]` (plus `60` on the 5s anchor) trained with pinball loss; 3-class direction head; **5s LONG/SHORT 3-class TP/SL outcome head and TP/SL excursion regression head (`configs/mtf_5s.yaml`, `mtf/model.py`, `mtf/trade.py`)**; temperature/isotonic/conformal calibration and reliability diagnostics beyond ECE/Brier/log-loss pending. |
| 8 | Trade planner (entry, SL, TP1-3, sizing, invalidation) | **Partial (2026-12-19):** fixed-barrier TP +4 / SL âˆ’4 bps LONG/SHORT outcome probabilities, predicted TP/SL excursion distances and an after-cost EV>0 trade rule with simulated barrier P&L (always-long/short baselines) in `mtf/evaluation.py` / `step3_test.py`. Still planned: ATR/structure-based adaptive TP/SL, partial TPs, trailing stops, risk-based sizing, next-open entry. |
| 9 | Backtesting, walk-forward, ablations, costs/regimes, multiple-testing diagnostics | Planned |
| 10 | Results analysis, figures, manuscript | Planned |

### 11.1 First end-to-end pipeline and baseline results (2026-12-19)

**What was added.** Three root-level click-to-run scripts: `step1_download_data.py` (downloads missing base streams `1h` from 2003-05-01, `1m` from 2021-01-01 and `1s` from 2026-11-19 for the focus pairs, rebuilds all nine derived intervals `5s, 10s, 30s, 5m, 10m, 15m, 30m, 4h, 1d`, and hard-fails if any interval/parquet for the model ladders is missing), `step2_train_validate.py` (trains the MTF Transformer, validates each epoch on a fixed validation subset, early-stops on validation loss, saves best/last checkpoints and `artifacts/mtf/train_val/{config.yaml,history.csv,metrics.jsonl,summary.json}`) and `step3_test.py` (evaluates the checkpoint once on a deterministically sampled test set; prints only the evaluated sample count and overall accuracy, and writes a full `verdict` to `artifacts/mtf/test/results.json`). `step3_test.py` compares forecasts against (a) all-zero quantiles and (b) unconditional training-set quantiles ("climatology"), and direction against the training class-prior / majority baseline; both are estimated on `mtf.train.baseline_samples` (65,536) training anchors only (`training_label_baselines` in `mtf/evaluation.py`). Configuration comes from `configs/mtf_default.yaml` sections `mtf.model`, `mtf.train`, `mtf.output`, merged with `configs/mtf_default.yaml` as the base for any other YAML. Important: `step2_train_validate.py` does **not** just use `--config` â€” it applies a block of hardcoded constants (default `configs/mtf_1m_multi.yaml`, 1m only, d_model 64 / 2 layers / 64 expert hidden, binary SELL/BUY, TP/SL Â±12 bps as down-weighted auxiliary heads) on top of the loaded YAML, so the effective config differs from the YAML unless those constants are edited. `step3_test.py` defaults to `checkpoints/mtf_1m_multi/best.pt` and `artifacts/mtf/test` (overridable with `--checkpoint`). Unit tests: `tests/` incl. `test_mtf_model.py` (29 tests in that file); full suite reported as 29+ (README Â§5).

**Protocol actually run.** Pair EURUSD; timeframes 1m, 5m, 15m, 1h, 4h, 1d (anchor 1m); lookbacks 2048/1024/512/512/256/128; 73 causal features per timeframe; train/val/test chronological splits as in Â§3 with 2-day embargo: train 1,546,024 anchors (2021-01-11 06:00 .. 2025-03-07 01:41 UTC), validation 331,711 (2025-03-09 21:01 .. 2026-01-28 19:52 UTC), test 330,056 (2026-01-30 19:52 .. 2026-12-18 22:00 UTC). Optimiser AdamW, lr 3e-4 with warmup/cosine, weight decay 0.01, batch 32, 12,800 anchors/epoch (fresh deterministic random subset), max 12 epochs, early-stopping patience 4 on validation loss, bf16 autocast. Validation subset 4,096 anchors; test subset 8,192 anchors; seed 1337. Training took 52.6 s on the RTX 5070 Ti Laptop GPU; early stopping stopped at epoch 5 with the best checkpoint from epoch 1 (validation loss 9.426 at epoch 1, then 9.525, 9.634, 11.462, 11.609 while training loss on the epoch subset fell from 12.031 to 7.426 â€” overfitting on the per-epoch subset). No test data influenced training, early stopping or model selection. Note: these are the `configs/mtf_default.yaml`-style 1m single-pair numbers; the current `step2_train_validate.py` defaults instead run the pooled multi-pair 1m configuration (d_model 64, 2 layers, 20 epochs, 2M samples/epoch, binary labels, Â±12 bps auxiliary trade heads), whose checkpoint is `checkpoints/mtf_1m_multi/best.pt`.

**Test results (single run, sampled test subset n = 8,192; returns in bps).**

| TF | pinball | zero-forecast pinball | pinball skill vs zero | median RMSE | zero-forecast RMSE | 80% interval coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1m | 0.5712 | 0.8608 | 0.3364 | 2.898 | 2.895 | 0.769 |
| 5m | 1.3151 | 1.9804 | 0.3359 | 6.591 | 6.590 | 0.830 |
| 15m | 2.3118 | 3.4862 | 0.3369 | 11.272 | 11.283 | 0.821 |
| 1h | 4.6962 | 7.1566 | 0.3438 | 21.737 | 21.786 | 0.826 |
| 4h | 9.1870 | 14.1619 | 0.3513 | 41.306 | 41.461 | 0.832 |
| 1d | 22.3626 | 36.3560 | 0.3849 | 99.042 | 102.249 | 0.815 |
| mean | 6.7407 | 10.6670 | 0.3482 | 30.474 | â€” | 0.816 |

Direction classification on the 1m anchor at horizon 12 candles (SELL/HOLD/BUY, dead zone Â±1.2 bps = round-trip cost at 0.6 bps/leg): accuracy 0.4539 (always-HOLD baseline on the same sample 0.4178), balanced accuracy 0.3908, macro-F1 0.3358, Brier 0.6257, log loss 1.0405, ECE (15 bins) 0.0197; class support SELL 2,445 / HOLD 3,423 / BUY 2,324; predicted counts SELL 1,521 / HOLD 6,354 / BUY 317; per-class recall SELL 0.238 / HOLD 0.878 / BUY 0.056. Learned gate mean weights: A technical 0.076, B price action/structure 0.078, C trend/momentum 0.073, D mean reversion 0.076, E volatility/risk 0.368, F statistical/ML 0.222, H regime 0.107 (entropy 1.723 vs max ln 7 â‰ˆ 1.946; max share 0.368 vs uniform 0.143).

**Sample counts and baselines (printed by `step3_test.py`).** Total 1m anchor rows 2,219,535; usable split anchors 2,207,791 (train 1,546,024 | validation 331,711 | test 330,056); 11,744 excluded for look-back warm-up / embargo; test anchors evaluated 8,192 (2.48% of the test split; sampling seed 1539 = research seed + 202); valid (anchor, horizon) entries per timeframe: 1m 40,960 | 5m 40,957 | 15m 40,946 | 1h 40,911 | 4h 40,751 | 1d 39,716; direction n = 8,192. Unconditional training-set quantile ("climatology") pinball baseline: model pinball skill **+2.68% on average** (5/6 timeframes better; range -1.93% at 1d to +4.85% at 1m; per timeframe: 1m 0.6004â†’+4.9%, 5m 1.3759â†’+4.4%, 15m 2.4089â†’+4.0%, 1h 4.8426â†’+3.0%, 4h 9.3476â†’+1.7%, 1d 21.9382â†’-1.9%). Direction class-prior baseline (train prior SELL 31.42% / HOLD 36.65% / BUY 31.93%; train-majority HOLD; its test accuracy 41.78%): model accuracy 45.39% (+3.60 pp), balanced accuracy 39.08%, macro-F1 33.58%, Brier 0.6257 vs prior 0.6600 (5.20% lower), log loss 1.0405 vs prior 1.0888 (4.44% lower), predicted HOLD 77.56% of the time, BUY recall 5.64%. Printed verdict: point forecast NO material skill vs no-change; intervals MODEST (+2.68% vs climatology); direction WEAK; economic/trading NOT EVALUATED.

**Interpretation and limitations (must accompany these numbers).** (i) This is a working baseline verifying the complete pipeline; it is *not* evidence of forecast skill or profitability. (ii) Median-forecast RMSE is essentially the no-change baseline (mean improvement +0.62%; 4/6 timeframes positive, only 1d above 1%), so the +34.82% pinball skill against all-zero quantiles mostly reflects predicted interval width/scale; against a proper unconditional training-set quantile baseline the improvement is only +2.68% on average (and -1.93% at 1d). (iii) The direction head mostly predicts HOLD, rarely BUY, and its balanced accuracy/macro-F1 are weak; one subset/seed/pair with no block-bootstrap or Diebold-Mariano inference. (iv) Labels are forward cumulative log returns with a cost dead zone, not the triple-barrier labels of Â§6.1. (v) No trade planner or cost-aware backtest was run, so no Sharpe, return or drawdown figures are claimed. (vi) The experiments are exploratory baseline checks; confirmatory tests must follow the pre-registered protocol in Â§8 once baselines, calibration and walk-forward folds are implemented.

### 11.2 5-second TP/SL (triple-barrier) pipeline and results (2026-12-19)

**What was added.** `configs/mtf_5s.yaml` (anchor 5s; timeframes `5s, 10s, 30s, 1m, 5m, 15m`; lookbacks 2048/1024/512/512/256/128; horizons 5s `[1,3,6,12,24,60]`, others `[1,3,6,12,24]`; 0.5-day embargo; `mtf.trade` enabled: TP +4 bps, SL âˆ’4 bps, horizon 180Ã—5s = 15 min, round-trip cost 1.2 bps; separate output dirs `checkpoints/mtf_5s` and `artifacts/mtf_5s`, so the earlier 1m checkpoint/results are preserved). `mtf/trade.py` simulates LONG and SHORT brackets on future high/low of the anchor timeframe: entry at the anchor close (deviation from Â§6.1 next-open entry for this simplified baseline), TP when `high â‰¥ entryÂ·(1+tp)` (long) or `low â‰¤ entryÂ·(1âˆ’tp)` (short), SL analogously, conservative same-candle tie â†’ SL first, TIMEOUT at horizon close; returns gross trade returns and realised MFE/MAE excursions in bps. `MultiTimeframeTransformer` gains optional `trade_head=True` (`trade_outcome` linear head â†’ (B,2,3) logits, `trade_level` linear head â†’ softplus (B,2,2) excursion bps; 18,189 extra parameters, total 2,314,329). `compute_losses` adds trade outcome cross-entropy (`outcome_weight=1`) and smooth-L1 excursion loss (`level_weight=1, beta=1`). `evaluation.py` adds `training_label_baselines` for trade priors/mean excursions (training anchors only), LONG/SHORT accuracy, resolved TP-vs-SL accuracy, TP/TIMEOUT/SL rates, Brier/log-loss vs training prior, excursion MAE vs mean baseline, and a simulated EV>0 rule (`EV_d = p(TP)Â·TP âˆ’ p(SL)Â·SL âˆ’ cost`; timeout P&L assumes 0 gross bps in the rule while the P&L simulation uses the realised horizon-close return) with win rate, average net bps/trade, profit factor and always-long/short/always-on baselines. `step2_train_validate.py` trains a configuration selected by its `--config` (its built-in defaults are the pooled multi-pair 1m setup, not this file) and `step3_test.py` evaluates whichever `--checkpoint` is given (default `checkpoints/mtf_1m_multi/best.pt`); the 5s run is obtained by passing `--config configs/mtf_5s.yaml --checkpoint checkpoints/mtf_5s/best.pt` (or editing the step2 constants). `step1_download_data.py` downloads the 1s base stream (from 2026-11-19), builds `5s,10s,30s`, and checks files for both the 5s and 1m model ladders. Unit tests extended to 29 passing in `tests/test_mtf_model.py`.

**Protocol actually run.** EURUSD; 5s anchor; timeframes 5s,10s,30s,1m,5m,15m; 73 features per timeframe; 5s data covers only `2026-11-19 .. 2026-12-18` (~30 days): 337,728 anchor rows, 319,085 usable split anchors (train 233,727 â€” 2026-11-19 04:16 .. 2026-12-10 09:54 UTC; validation 42,258 â€” 2026-12-10 21:55 .. 2026-12-15 15:09 UTC; test 43,100 â€” 2026-12-16 03:09 .. 2026-12-18 22:00 UTC), 18,643 excluded (look-back warm-up/embargo). AdamW lr 3e-4, weight decay 0.01, batch 32, 16,000 anchors/epoch, max 12 epochs, patience 4 on validation loss (validation subset 4,096 anchors; test 8,192 anchors, 19.01% of test split, seed 1539; direction n = 8,186, valid trade labels n = 8,166; baselines from 65,536 training anchors only). Training took 76.4 s on the RTX 5070 Ti Laptop GPU; 5 epochs ran, early stopping selected **epoch 1** (validation loss 4.1044; epochs 2â€“5: 4.7253, 5.5152, 6.3149, 7.2431, while training loss fell 4.3572 â†’ 2.6078 â€” clear overfitting). No test data influenced training, early stopping or model selection.

**Test results (single run, n = 8,166â€“8,192 sample; bps).** Forecast pinball skill vs unconditional training-set quantiles: 5s +3.3%, 10s +3.8%, 30s +4.5%, 1m +4.7%, 5m +3.8%, 15m +2.3% (mean +3.7%; 6/6 timeframes better; range +2.34% to +4.71%), versus +35.3% mean against the weak all-zero-quantile baseline; median RMSE is essentially the no-change RMSE (mean skill +0.5%, 2/6 timeframes positive, 1 above 1%). Direction (5s, 60 candles = 5 min, Â±1.2 bps dead zone): accuracy 49.27% vs train-majority 48.66% (+0.61 pp), balanced accuracy 37.93%, macro-F1 33.95%, Brier 0.6086 vs class-prior 0.6330 (3.85% lower), log loss 1.0196 vs 1.0508 (2.96% lower), ECE 0.0304; class support SELL 2,111 / HOLD 3,983 / BUY 2,092; predicted SELL 444 / HOLD 6,421 / BUY 1,321; recall SELL 5.92% / HOLD 87.32% / BUY 20.55%. Learned gate mean weights: A 10.69%, B 10.25%, C 11.15%, D 8.51%, E 18.91%, F 27.50%, H 13.00% (entropy 1.853, max share 27.50%).

**TP/SL outcome head (TP +4 / SL âˆ’4 bps, 180Ã—5s horizon; base rates LONG SL 22.13% / TIMEOUT 56.83% / TP 21.04%; SHORT SL 21.04% / TIMEOUT 56.83% / TP 22.13%).** LONG: 3-class accuracy 56.58% (train-majority TIMEOUT baseline 50.47%), resolved TP-vs-SL accuracy 27.42%, TP-first rate 24.4%, TIMEOUT 50.5%, SL 25.1%, Brier 0.5197 vs prior 0.6287 (17.3% lower), log loss 0.8861 vs prior 1.0446 (15.2% lower), mean predicted probs SL 27.25% / TIMEOUT 50.17% / TP 22.58%, excursion MAE 1.86 vs mean baseline 2.01 bps (+7.61% skill; predicted TP 2.05 vs realised 2.82 bps, predicted SL 2.40 vs realised 3.01 bps). SHORT: accuracy 56.37%, resolved accuracy 26.58%, TP 25.1% / TIMEOUT 50.5% / SL 24.4%, Brier 0.5201 vs 0.6287, log loss 0.8864 vs 1.0446, predicted probs SL 22.56% / TIMEOUT 50.17% / TP 27.28%, excursion MAE 1.85 vs 2.01 bps (+7.72%; predicted TP 2.37 vs realised 3.01, predicted SL 2.06 vs realised 2.82). Mean resolved TP-vs-SL accuracy 27.00%.

**Simulated trade rule after cost (1.2 bps round-trip).** `EV_d = p(TP)Â·4 âˆ’ p(SL)Â·4 âˆ’ 1.2` was negative in both directions at every test anchor, so the rule selected **0 trades** (`NO_TRADES`). Same-sample always-trade references: always-long 8,166 trades, TP-first win rate 24.43%, average net **âˆ’1.206 bps/trade**, PF 0.400; always-short win rate 25.10%, average net **âˆ’1.194 bps/trade**, PF 0.405; always-on best direction win rate 24.81%, average net âˆ’1.199 bps/trade, PF 0.403. Resolved-trade breakeven win rate for symmetric Â±4 bps barriers with 1.2 bps cost is 65.0% (ignoring timeout close P&L); the unconditional base TP-first rate is ~24â€“25% overall (~48% among resolved trades).

**Interpretation and limitations (must accompany these numbers).** (i) **Win rate â‰  classification accuracy:** a TP-first outcome is a win rate; the head's 3-class accuracy is inflated because TIMEOUT is the majority class, and its resolved TP-vs-SL accuracy (~27%) is weak. Its outcome probabilities do beat the training prior on Brier/NLL (~15â€“17% lower) and show modest calibration, and the excursion head beats a constant-mean baseline by ~7.6%, but the excursion head under-predicts large excursions (predicted 2.05â€“2.40 vs realised 2.82â€“3.01 bps). (ii) **No evidence of an after-cost edge:** the EV rule trades nothing, and unconditional long/short lose ~1.2 bps per trade after a 1.2 bps cost; predicted/realised excursions (~2â€“3 bps) are barely above costs. (iii) **Data and validation limits:** 5s data is only ~30 days (train ~21 days, test ~3 days), validation loss diverged after epoch 1 (overfitting), and results are one pair/seed/barrier setting with no block-bootstrap, walk-forward folds, spread/slippage model, position sizing or multi-pair replication. (iv) Entry is at the anchor close rather than next-candle open, barriers are fixed bps (not ATR/structure-adaptive), and tie handling is SL-first. (v) This is a simulated fixed-barrier evaluation on sampled test anchors, not a live-trading backtest; no Sharpe, return or drawdown claims are made. (vi) The earlier 1m results in Â§11.1 are unchanged and should not be mixed with these 5s numbers.

**Phase 2 verification commands**

```powershell
# unit + integration tests (GPU required)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# prepare/validate the six-timeframe dataset on real data (see manifest)
.\.venv\Scripts\python.exe scripts\prepare_mtf.py --pairs EURUSD --timeframes 1m 5m 15m 1h 4h 1d --anchor 1m

# fast check while 5m/15m are being built:
.\.venv\Scripts\python.exe scripts\prepare_mtf.py --pairs EURUSD --timeframes 1h 4h 1d --anchor 1h
```

---

"> **Doc note (2026-12-19):** this protocol was checked against src/fxtrade/**, configs/*.yaml and step1-3*.py.
> Corrections applied: (a) step2_train_validate.py defaults to the pooled multi-pair 1m config
> (configs/mtf_1m_multi.yaml) with hardcoded constants applied over the YAML, not mtf_5s.yaml;
> step3_test.py defaults to checkpoints/mtf_1m_multi/best.pt and prints only the sample count and
> overall accuracy, writing a full verdict to esults.json; (b) step1 rebuilds all nine derived
> intervals and hard-fails if any required parquet is missing; (c) model counts: 2,296,140 without the
> trade head, 2,314,329 with it; (d) optional pair/session conditioning is off by default; (e) MTF
> metrics use deterministic sampled subsets with a fixed non-overlapping stride subset. Â§11.1/Â§11.2
> numbers remain the recorded single-run results.

---

## 12. Reproducibility rules"

* Every run records its merged YAML config, seed, package versions, git-less folder state via manifest hashes of raw parquet files, and timestamps.
* Raw data is immutable; derived bars carry a manifest with base stream, resample rule, row counts and build time.
* Cleaning reports and normalization statistics are stored in the preparation manifest.
* A result is only reportable if it can be regenerated from a config plus raw data with the documented command.
* Never edit the test set after evaluation; exploratory analyses are reported separately from confirmatory tests.
