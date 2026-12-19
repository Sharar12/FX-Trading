# Literature Review and Research Positioning (Phase 1)

**Project:** Multi-Timeframe Forex Forecasting and Probabilistic Trade Decision-Making Using a Hybrid Mixture-of-Experts Deep Learning Architecture

**Status:** Phase 1 deliverable (literature review, feasibility and hypotheses). No empirical results are reported here. Citations are real publications corresponding to `paper/references.bib`; arXiv metadata was checked against the arXiv API in December 2026. Preprints are explicitly identified as such where they are cited.

---

## 1. Review scope and method

The review covers the bodies of work needed to motivate and evaluate the proposed system:

1. foreign-exchange (FX) predictability, technical analysis and market microstructure;
2. deep learning for financial time series and FX;
3. Transformer and other neural architectures for long-horizon and probabilistic forecasting;
4. multi-scale / multi-timeframe information fusion;
5. mixture-of-experts (MoE), multi-task learning and stacked ensembles;
6. probabilistic calibration and uncertainty quantification;
7. event-based (triple-barrier) labelling, meta-labelling and trade planning;
8. backtest methodology, multiple-testing control and trading costs.

The review separates **published findings** (attributed to their sources) from **project hypotheses** (Section 9), which remain untested until Phases 5-9. It does not claim that the proposed architecture is superior; several cited results counsel caution about Transformer complexity and about apparent profitability in financial backtests.

---

## 2. FX predictability, technical analysis and market microstructure

The efficient-market view holds that prices should be close to unforecastable from public information [@malkiel2003efficient]. The adaptive-markets view argues that predictability varies over time with changing risk preferences, institutional structure and market ecology [@lo2004adaptive]. FX is a plausible setting for time-varying predictability: trading is decentralised and continuous, participants differ sharply in horizon (from milliseconds to months), and volatility and liquidity cluster in time.

Empirical work on technical analysis in FX does not support the view that technical rules are uniformly worthless. Survey evidence collected from FX professionals shows that technical analysis is widely used, particularly at horizons from minutes to weeks [@taylor1992use; @menkhoff2007obstinate], and early genetic-programming tests reported that some technical trading rules earned out-of-sample excess returns before costs and after allowing for interest differentials [@neely1997technical]. For equities, simple technical rules produced return predictability that was not explained by a random walk in the 1960-1980s [@brock1992simple], although the wider evidence across markets is mixed and sensitive to data snooping, transaction costs and market conditions [@park2007what]. The standard practitioner literature formalises multi-timeframe reasoning: a shorter-timeframe signal is judged differently when it aligns with or contradicts a longer-timeframe trend [@murphy1999technical; @pring2002technical]. This reasoning is, however, largely heuristic; it has not often been tested as a rigorous, point-in-time machine-learning hypothesis.

FX has distinctive structural features that matter for research design:

* **Decentralised trading and variable spreads.** There is no single exchange or consolidated tape; spreads vary across venues, pairs, time-of-day and volatility regimes [@bessembinder1994bid; @mancini2013liquidity]. Algorithmic trading has become a dominant share of interbank flow and has changed liquidity dynamics [@chaboud2014rise]. A backtest using only mid or bid prices with a constant cost is therefore an optimistic baseline, which is why cost and threshold sensitivity must be part of the evaluation.
* **Carry, risk premia and peso problems.** Carry strategies and common currency risk factors produce return comovement [@lustig2011common; @menkhoff2012carry], and rare disaster/peso events can make naive backtests overstate carry-trade returns [@burnside2011peso]. This motivates evaluating tail outcomes, drawdowns and regime dependence rather than only average returns.
* **Volume proxy.** Spot FX has no centralised volume. Tick volume from a data aggregator is a proxy for activity, not consolidated traded volume. Any claim involving volume must be labelled accordingly.
* **Volatility clustering and regimes.** GARCH-type models capture conditional heteroskedasticity [@engle1982autoregressive; @bollerslev1986generalized], regime-switching models capture shifts in mean/variance states [@hamilton1989new; @hamiltonsusmel1994autoregressive], and realised-volatility models capture long-memory volatility persistence [@corsi2009simple]. These provide volatility features and baseline risk models, not return forecasts.
* **Statistical discipline.** With many candidate signals, cross-sectional and time-series return predictability findings are vulnerable to selective reporting [@harvey2016cross]. FX forecasting papers therefore need pre-specified baselines, out-of-sample testing and explicit multiple-testing controls.

**Implication for this project.** Use `bid` OHLC data with explicit documentation of the price type and of the cost model; treat tick volume as a proxy; include volatility/regime features and baselines; report cost sensitivity and worst-case drawdowns. Do not claim profitability from gross returns alone.

---

## 3. Deep learning for financial time series and FX

Deep neural networks have become a standard empirical tool in asset pricing and financial forecasting. Gu, Kelly and Xiu [@gu2020empirical] showed that tree ensembles and shallow neural networks improve out-of-sample predictions of US equity returns relative to linear models, with gains that vary by horizon and predictor set. Systematic reviews document a large and growing literature applying recurrent, convolutional and attention architectures to stock and FX prediction [@sezer2020financial; @hu2021survey].

For FX specifically:

* Hybrid autoencoder-LSTM architectures have been applied to currency time series [@bao2017deep]; LSTM networks with carefully controlled inputs have been reported to produce profitable stock-index and FX-style trading signals in some studies [@fischer2018deep].
* High-frequency deep learning on limit-order-book data (DeepLOB) learns local price-formation patterns from order flow [@zhang2019deeplob], and Sirignano and Cont [@sirignano2019universal] show that deep networks can capture universal, stationary features of price formation in a large proprietary equities dataset. These results rely on order-book/flow data that our project does **not** have, so they bound what can be expected from OHLCV-only inputs.
* Multi-horizon neural momentum models have been evaluated as trading signals [@lim2019enhancing], and deep hedging end-to-end optimises a trading policy under frictions [@buhler2019deep]. Both lines replace point forecasts with decision-oriented objectives; they are relevant to, but distinct from, our probability-first design.
* Comparative studies on FX data report that architecture choice matters less than data design, regularisation and evaluation protocol; benchmark rankings are sensitive to horizon, currency pair and period [@zafeiriou2024comparative; @saadati2024forecasting; @atha2022deep]. A multivariate comparison of econometric, machine-learning and deep models for exchange-rate forecasting likewise found no uniform winner [@kaushik2020forecasting]. Earlier work also decomposed stock prices into multiple frequency components to discover trading patterns [@zhang2017stock]; a mean-reversion expert is motivated by the statistical-arbitrage and pairs-trading literature [@avellaneda2010statistical; @gatev2006pairs].

**Published consensus / tensions.** Deep models can extract non-linear predictive structure from financial data, but reported gains are often modest after realistic costs, sensitive to data-snooping, and sometimes fragile out of sample. Complexity alone is not evidence of superiority.

**Implication for this project.** Compare every deep component against simple baselines (logistic regression, tree ensembles, single-timeframe models), hold the information set constant, and never present deep-model performance without cost-aware and multiple-testing evaluation.

---

## 4. Transformers and sequence architectures for forecasting

The Transformer [@vaswani2017attention] replaced recurrence with self-attention and became the dominant architecture for sequence modelling. In time-series forecasting, several variants address the quadratic cost of attention over long inputs:

* **Informer** [@zhou2021informer] introduced ProbSparse attention and a generative-style decoder for long sequence forecasting.
* **Autoformer** [@wu2021autoformer] decomposes series into trend and seasonal components and replaces dot-product attention with auto-correlation.
* **FEDformer** [@zhou2022fedformer] performs attention in a frequency-enhanced decomposed representation.
* **PatchTST** [@nie2023patchtst] tokenises sub-sequences ("patches") and uses channel independence, reporting strong long-horizon results with reduced complexity.
* **Temporal Fusion Transformer (TFT)** [@lim2021tft] combines variable selection, recurrent local processing and interpretable multi-horizon attention, and explicitly supports known-future covariates. Its multi-horizon, quantile-output formulation is close in spirit to the multi-head outputs required here.
* **N-BEATS** [@oreshkin2020nbeats] and **DeepAR** [@salinas2020deepar] represent complementary inductive biases: deep basis expansion and autoregressive probabilistic forecasting, respectively.
* **Scaleformer** [@shabani2022scaleformer] iteratively refines forecasts across multiple temporal scales, directly exploiting a multi-resolution representation.

An important counterpoint is provided by Zeng et al. [@zeng2023transformers], who show that a simple linear model (DLinear) can outperform sophisticated Transformer forecasters on several standard long-horizon benchmarks when the experimental protocol is canonicalised. Their conclusion is not that attention is useless, but that reported Transformer gains are often due to benchmark artefacts and that simple baselines are essential. Convolutional sequence models (TCNs built from dilated causal convolutions [@vandenoord2016wavenet; @bai2018tcn]) are strong non-attention alternatives for local temporal structure and are practical on a laptop GPU.

For financial data, the signal-to-noise ratio is far lower than in the benchmark datasets typically used by long-horizon forecasting papers, and non-stationarity is severe. A large model can easily memorise noise. Transformer capacity should therefore be justified by out-of-sample incremental value, not by parameter count. Standard optimisation and regularisation components used in our implementation follow the literature: Adam [@kingma2015adam], decoupled weight decay (AdamW) [@loshchilov2019decoupled], layer normalisation [@ba2016layer], GELU activations [@hendrycks2016gelu] and dropout [@srivastava2014dropout].

**Implication for this project.** Implement at least one strong non-attention baseline (TCN/GRU/linear) beside the multi-timeframe Transformer, use patch-based tokenisation for each timeframe encoder, constrain model capacity, and apply early stopping, weight decay and dropout. Report results with and without attention/cross-timeframe fusion.

---

## 5. Multi-timeframe and multi-scale fusion

The multi-timeframe idea has deep roots in discretionary technical analysis [@murphy1999technical; @pring2002technical]: trend, support/resistance and momentum are interpreted at multiple horizons, and alignment across horizons is treated as higher-quality evidence. Yet the academic literature that learns joint representations across several chart timeframes in a statistically controlled way is sparse. Most related work falls into three groups:

1. **Hierarchical and multi-scale architectures.** Scaleformer [@shabani2022scaleformer] and patch-based tokenisation [@nie2023patchtst] show that multi-resolution representations help generic long-horizon forecasting. These operate on downsampled views of a single series rather than on independently observed timeframe streams with different renewal/missingness patterns.
2. **Cross-series / multivariate fusion.** Models such as TFT [@lim2021tft] learn interactions among covariates, and deep FX studies combine multiple currency pairs or indicators [@saadati2024forecasting; @kaushik2020forecasting]. Cross-asset and cross-timeframe fusion are conceptually distinct: the first shares information across instruments at one clock, the second across resolutions of the same instrument.
3. **Causal sequence models on resampled bars.** TCNs and Transformers can be applied to resampled bars, but naive concatenation of timeframes (e.g., stacking a 1d series into a 1m sequence) causes leakage unless candle availability is respected. The critical discipline is point-in-time alignment: a 1d candle is known only when it closes, and a 1m decision that falls inside a forming 1d candle may only use completed candles and the current (partial) 1m information.

To our knowledge, no widely cited peer-reviewed study jointly trains a shared model with **six synchronised timeframe-specific input branches and heads** on FX while enforcing strict candle-close availability, and then compares it with single-timeframe and non-attention baselines under the same evaluation protocol. This is a genuine gap, but it is a gap in evidence, not a guarantee that the proposed architecture will outperform simpler alternatives.

**Implication for this project.** Formalise point-in-time alignment (implemented in Phase 2: `available_at = bar_open + timeframe_duration`), keep completion status and staleness explicit, and design ablations that remove cross-timeframe fusion while keeping the same information set as closely as possible.

---

## 6. Mixture-of-experts, multi-task learning and stacked ensembles

A mixture of experts combines several specialised sub-models ("experts") through a learned gating network rather than fixed weights. Jacobs et al. [@jacobs1991adaptive] introduced adaptive mixtures in which the gate and experts are trained jointly. Shazeer et al. [@shazeer2017moe] made MoE layers practical at scale with sparse, noisy top-k gating and load-balancing losses; Switch Transformers [@fedus2022switch] simplified this to top-1 routing. Ma et al. [@ma2018mmoe] proposed multi-gate MoE (MMoE) for multi-task learning: each task has its own gate over shared experts, allowing tasks to share representation while still specialising. These results are mainly from language, vision and recommendation tasks; their transfer to financial time series is a hypothesis, not an established result.

Ensemble learning provides a complementary, empirically robust tradition: stacked generalisation [@wolpert1992stacked], random forests [@breiman2001random], gradient-boosted trees (XGBoost [@chen2016xgboost]; CatBoost [@prokhorenkova2018catboost]) and deep ensembles. Two design distinctions matter for this project:

* **Expert diversity.** Experts based on different methodologies (technical indicators, price action, trend/momentum, mean reversion, volatility, statistical/ML models) will only improve the ensemble if their errors are not perfectly correlated and if their out-of-sample outputs are combined using data not used to fit the experts.
* **Meta-learner integrity.** A trained meta-learner must see out-of-fold expert predictions; fitting gate weights on the same data that trained the experts overfits and invalidates performance claims. In our design, expert predictions for the meta-learner will be generated via purged, chronological out-of-fold folds, and the meta-learner/calibrator will be fitted on a separate calibration split.

**Our design position.** Expert diversity is an empirical question. The project will implement simple expert baselines first (technical-rule scores, logistic regression, tree ensembles) and only then the MoE. Gating must be interpretable enough to diagnose collapse (one expert receiving all weight) and equipped with load-balancing regularisation. The gate is learned from data, never hand-assigned fixed weights.

---

## 7. Probabilistic forecasting and calibration

Financial decisions are inherently probabilistic: a BUY/SELL/HOLD probability is only useful if it is calibrated and discriminating. Relevant methods include:

* **Quantile regression and proper scoring rules.** Koenker and Bassett [@koenker1978regression] introduced quantile regression; Gneiting and Raftery [@gneiting2007strictly] establish proper scoring rules (CRPS, log score, Brier score, pinball loss) for probabilistic forecast evaluation. Gneiting et al. [@gneiting2007probabilistic] formalise calibration and sharpness. Modern probabilistic sequence models (DeepAR [@salinas2020deepar], TFT [@lim2021tft]) output distribution parameters or quantiles directly.
* **Calibration of neural classifiers.** Guo et al. [@guo2017calibration] showed that modern deep networks are often overconfident; temperature scaling on a held-out validation set is a simple and usually effective post-hoc fix. Niculescu-Mizil and Caruana [@niculescu2005predicting] compared Platt scaling, isotonic regression and histogram binning. Reliability diagrams, expected calibration error (ECE), Brier score [@brier1950verification] and negative log-likelihood are standard diagnostics.
* **Regression calibration.** Kuleshov et al. [@kuleshov2018calibrated] proposed recalibrating predictive distributions by learned quantile mapping; this is relevant to forecast quantiles beyond classification.
* **Conformal prediction.** Conformal methods give distribution-free finite-sample coverage under exchangeability [@vovk2005algorithmic; @angelopoulos2021gentle]. Conformalized quantile regression [@romano2019conformal] combines quantile regression with conformal calibration. In time series, exchangeability is violated; coverage claims must be checked under chronological/block calibration and regime shift.
* **Selective prediction.** Chow [@chow1970optimum] formalises the trade-off between error and rejection; abstention (HOLD / no trade) is valuable when the cost of a wrong trade exceeds its expected gain.

**Implication for this project.** Separate model fitting, calibration (validation) and evaluation (test); report both sharpness and calibration; calibrate BUY/SELL/HOLD probabilities with temperature scaling and reliability plots; and evaluate quantile forecasts with pinball loss, empirical coverage and CRPS. Calibration does not create predictive edge â€” it only makes stated probabilities honest.

---

## 8. Triple-barrier labelling, meta-labelling, trade planning and evaluation

### 8.1 Event-based labels

LÃ³pez de Prado [@lopezdeprado2018advances; @lopezdeprado2020machine] argues that fixed-horizon direction labels discard path information and proposes the **triple-barrier method**: for each event, set an upper profit-taking barrier, a lower stop-loss barrier and a vertical time barrier; label the outcome by which barrier is touched first. Related concepts include meta-labelling (a secondary model decides whether to act on a primary signal), sample uniqueness weights and purged/embargoed cross-validation. While widely used in quantitative-finance practice, large-sample peer-reviewed evidence for triple-barrier labels in FX is limited; their benefit is an empirical question for this project.

### 8.2 Trade planning and risk management

Position sizing and barrier placement are not neutral post-processing. A strategy's realised Sharpe ratio and drawdown depend on volatility targeting, stop distance and holding period. Volatility models such as GARCH [@bollerslev1986generalized] and realised-volatility regressions [@corsi2009simple] give causal inputs for barrier widths and sizing. The project's trade planner will consider several SL/TP configurations and select among them using validation-period outcomes, never test-period data. Entry at the next bar's open (not the current close), a documented cost per round trip, and explicit invalidation rules are required; otherwise backtests are optimistic.

### 8.3 Forecast comparison and backtest overfitting

Forecast accuracy comparisons require tests with correct null distributions; the Diebold-Mariano test [@diebold1995comparing] and the model confidence set [@hansen2011model] are standard, while White's reality check [@white2000reality] addresses data-snooping across many strategies. Backtest overfitting is a first-order risk: selection among many configurations inflates Sharpe ratios [@bailey2014deflated; @bailey2017probability], and multiple-testing corrections are essential [@harvey2016cross]. Trading costs can erase most of the apparent profitability of anomalies [@novymarx2016taxonomy]; in FX, spreads and slippage vary over time [@bessembinder1994bid; @mancini2013liquidity]. Walk-forward evaluation is the appropriate protocol for time-series strategies [@pardo2008evaluation].

**Implication for this project.** We will pre-register the baseline set, use chronological train/validation/test splits with purging and embargo, use out-of-fold predictions for any stacked meta-learner, calibrate only on validation data, evaluate on the test period once, and report deflated performance diagnostics plus cost/threshold sensitivity. Backtests will be reported as experiments, not as evidence of future profitability.

---

## 9. Synthesis, research gaps and project hypotheses

| Theme | Published evidence | Open gap / tension | Project hypothesis (to be tested) |
|---|---|---|---|
| Transformer architectures | Strong results on benchmarks; simple linear baselines can match or beat Transformers [@zeng2023transformers; @nie2023patchtst; @lim2021tft] | Low-signal financial data + non-stationarity; multi-horizon calibration | **H1:** Patch-based per-timeframe Transformer with cross-timeframe fusion improves calibrated skill (RMSE/pinball/coverage) over single-timeframe and TCN/linear baselines out of sample, if at all, only modestly. |
| Multi-timeframe fusion | Heuristic support in technical analysis [@murphy1999technical; @pring2002technical]; multi-scale neural models help generic forecasting [@shabani2022scaleformer] | Rigorous, leakage-free, simultaneously trained six-timeframe model on FX | **H2:** Cross-timeframe attention adds measurable value beyond a same-information-set model with no cross-timeframe attention; leakage checks are essential. |
| Specialist experts and MoE | MoE/MMoE work in ML benchmarks [@shazeer2017moe; @ma2018mmoe]; ensembles help in asset pricing [@gu2020empirical] | Transfer to financial specialist experts and learned gating | **H3:** A learned gate over methodology-diverse experts outperforms the best single expert and simple averaging, provided the gate is trained on out-of-fold predictions with load-balancing. |
| Probabilistic BUY/SELL/HOLD | Calibration/variance methods well established [@guo2017calibration; @gneiting2007strictly]; quantile models scalable [@lim2021tft; @romano2019conformal] | Calibration under regime shift and time-series dependence | **H4:** Probabilistic triple-barrier labels with calibrated probabilities yield better risk-adjusted net returns than direction-only classifiers, without harming accuracy. |
| Trade planning | Barriers/sizing standard in practice [@lopezdeprado2018advances]; volatility clustering robust [@bollerslev1986generalized] | Whether adaptive SL/TP/sizing improves net outcomes vs fixed barriers | **H5:** Validation-selected ATR/structure-based SL/TP and volatility-scaled position sizing improve net Sharpe and reduce drawdown relative to fixed barriers and constant sizing, after costs. |
| Costs and regimes | Costs materially affect profitability [@novymarx2016taxonomy; @bessembinder1994bid]; regimes matter [@hamilton1989new] | FX-specific cost-regime interaction in multi-timeframe models | **H6:** Net edge is concentrated in specific volatility/session regimes and vanishes as per-leg cost exceeds a threshold; cost sensitivity will be reported explicitly. |
| Evaluation validity | Backtest overfitting and multiple testing are severe [@bailey2017probability; @white2000reality] | Many FX deep-learning papers report single-split gross results | **H7:** After chronological splits, purging/embargo, cost sensitivity and deflated metrics, any surviving edge will be substantially smaller than naive backtests suggest. |

### Identified gaps addressed by this project

1. **Leakage-safe multi-timeframe learning.** No standard open pipeline enforces candle-close availability across six resampled FX timeframes with GPU-only causal features and point-in-time alignment. Phase 2 implements this.
2. **Specialist diversity with learned gating.** Methodology-diverse experts (technical, price action, trend, mean reversion, volatility, statistical/ML, regime) are rarely combined in a leakage-safe, out-of-fold-gated ensemble for FX.
3. **Probabilistic, cost-aware decision evaluation.** Most FX deep-learning papers report direction accuracy or gross returns; this project separates forecast quality, calibration and net trading value, with cost/threshold sensitivity.
4. **Ablation-first evidence.** The contribution is not an asserted architecture but a reproducible comparison: single-timeframe vs multi-timeframe, expert vs ensemble, deterministic vs probabilistic, fixed vs adaptive trade planning.

### Project status (code-verified, 2026-12-19)
**Implementation status (verified against src/fxtrade/**, configs/*.yaml, step1-3*.py).** Phase 1â€“2
code is in place: cleaning/ingestion, point-in-time as-of synchronization, causal GPU features
(73 MTF blocks; the separate 49-feature builder for classification/forecasting), train-only
normalization, chronological splits with time embargo, and GPU evaluation with train-only baselines.
The MultiTimeframeTransformer (7 experts, learned gate, quantile/direction heads, optional TP/SL
trade heads) and the 100-step forecast zoo (logit/mlp/lstm/gru/tcn/transformer) are implemented
and have been run. Run-script defaults: step2_train_validate.py defaults to the pooled multi-pair
1m config (configs/mtf_1m_multi.yaml, hardcoded constants applied over the YAML), while
configs/mtf_5s.yaml is the 5s triple-barrier config; step3_test.py defaults to
checkpoints/mtf_1m_multi/best.pt and writes rtifacts/mtf/test/results.json with a verdict.
paper/research_protocol.md Â§11 records the 1m and 5s result tables and their limitations.
### What is *not* claimed

* We do not claim that technical analysis, deep learning or MoE produces profitable FX trading.
* We do not claim that Transformers are superior to simpler models; H1 is deliberately two-sided.
* We do not claim that calibrated probabilities imply positive expected value; calibration and economic value are separate tests.
* Results from other markets, higher-frequency order-book data or different cost structures are not assumed to transfer to our OHLCV-only Dukascopy dataset.

---

## 10. References

All entries are available in `paper/references.bib` (BibTeX). The list below is a reading guide; the `.bib` file is authoritative for bibliographic fields.

* **Transformers / forecasting:** Vaswani et al. (2017); Zhou et al. (2021); Wu et al. (2021); Zhou et al. (2022); Nie et al. (2023); Zeng et al. (2023); Shabani et al. (2022); Lim et al. (2021); Oreshkin et al. (2020); Salinas et al. (2020); Bai et al. (2018); van den Oord et al. (2016).
* **MoE / ensembles:** Jacobs et al. (1991); Shazeer et al. (2017); Fedus et al. (2022); Ma et al. (2018); Wolpert (1992); Breiman (2001); Chen and Guestrin (2016); Prokhorenkova et al. (2018).
* **Deep learning in finance / FX:** Gu et al. (2020); Fischer and Krauss (2018); Sezer et al. (2020); Bao et al. (2017); Zhang et al. (2017); Zhang et al. (2019); Sirignano and Cont (2019); Lim et al. (2019); BÃ¼hler et al. (2018); Hu et al. (2021); Zafeiriou and Kalles (2024); Saadati and Manthouri (2024); Atha and Bolla (2022); Kaushik and Giri (2020).
* **FX / technical analysis / microstructure:** Malkiel (2003); Lo (2004); Taylor and Allen (1992); Neely et al. (1997); Brock et al. (1992); Park and Irwin (2007); Menkhoff and Taylor (2007); Murphy (1999); Pring (2002); Lustig et al. (2011); Menkhoff et al. (2012); Burnside et al. (2011); Bessembinder (1994); Mancini et al. (2013); Chaboud et al. (2014).
* **Volatility / regimes / mean reversion:** Engle (1982); Bollerslev (1986); Hamilton (1989); Hamilton and Susmel (1994); Corsi (2009); Avellaneda and Lee (2010); Gatev et al. (2006).
* **Labels, probabilities, calibration:** LÃ³pez de Prado (2018, 2020); Koenker and Bassett (1978); Gneiting and Raftery (2007); Gneiting et al. (2007); Brier (1950); Niculescu-Mizil and Caruana (2005); Guo et al. (2017); Kuleshov et al. (2018); Vovk et al. (2005); Romano et al. (2019); Angelopoulos and Bates (2021); Chow (1970).
* **Evaluation / methodology:** Diebold and Mariano (1995); White (2000); Hansen et al. (2011); Bailey and LÃ³pez de Prado (2014); Bailey et al. (2017); Harvey et al. (2016); Novy-Marx and Velikov (2016); Pardo (2008); Kingma and Ba (2015); Loshchilov and Hutter (2019); Ba et al. (2016); Hendrycks and Gimpel (2016); Srivastava et al. (2014).
