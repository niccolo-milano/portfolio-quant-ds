# Project 03: Volatility Forecasting & VaR Backtesting

> **Status:** Completed. **Phase 1** (data architecture, vendor quality audit, stylized facts), **Phase 2** (walk-forward GARCH/GJR and HAR-type forecasting, with out-of-sample evaluation) and **Phase 3** (VaR backtesting against a Historical Simulation benchmark) are done. The main result is a documented comparison, not a trading signal: see Sections 4 and 5 for what the evidence does and does not support.

## 1. Project Overview & Financial Motivation
Financial return series exhibit near-zero linear autocorrelation in levels ($r_t$) but strong temporal persistence in conditional variance ($r_t^2$), alongside leptokurtic tails and asymmetric reactions to negative shocks.

This project builds a volatility forecasting and model validation pipeline across European equity indices and foreign exchange. It compares parametric conditional heteroskedasticity models (**GARCH(1,1)-t**, **GJR-GARCH(1,1)-t**) against linear **HAR-type** baselines, one fitted on a range-based variance proxy and one on squared returns. The forecasts are then mapped into 95% and 99% Value-at-Risk and backtested with Kupiec and Christoffersen tests against a model-free 250-day Historical Simulation benchmark.

## 2. Asset Universe & Data Quality Audit (2009–2025)
Raw daily `OHLC` data are extracted via `yfinance` and frozen in `data/raw_market_data_2009_2025.parquet` for exact reproducibility. All series are mapped onto the **EURO STOXX 50** master trading calendar (`2009-01-05` to `2025-12-30`, **4,263 trading days** per asset; **12,789 total rows**).

| Ticker | Asset Class | Total Obs (`n_obs`) | Holiday FFill (`n_ffilled`) | Repaired OHLC (`n_repaired`) | Zero-Return Days (`n_zero_return`) | Scorable Days (`n_scorable`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`^STOXX50E`** | European Equity Index | 4,263 | 0 | 0 | 2 | 4,260 |
| **`FTSEMIB.MI`** | Italian Equity Index | 4,263 | 15 | 0 | 21 | 4,226 |
| **`EURUSD=X`** | Foreign Exchange | 4,263 | 5 | 5 | 26 | 4,226 |

### Data Hygiene & Repair Policy
* **Causal Holiday Alignment:** Missing closes on local holidays are causally forward-filled (`is_ffilled`), while intraday `Open/High/Low` remain `NaN`.
* **Vendor OHLC Repair (`ohlc_tol_pct = 0.1%`):** Any observation where `Close` falls outside `[Low, High]` by more than $0.1\%$ of price is treated as a vendor feed error (`is_repaired = True`), masked to `NaN`, and causally forward-filled. The rule catches 5 prints on `EURUSD=X` (e.g., `2010-07-01`, Close $2.16\%$ above the daily High). Repairs move the excess kurtosis of `EURUSD=X` from 2.32 to 2.49 and leave the equity indices unchanged.
* **Spike Scan:** one spike-and-reversal is flagged (`FTSEMIB.MI`, `2020-03-13`); it was cross-checked against `^STOXX50E` and kept as a genuine market move.
* **Scorable Mask (`is_scorable`):** Non-trading days, repaired days, zero-return days, and post-gap days (`follows_gap`) are excluded from loss evaluation so that multi-day returns and zero variance proxies do not distort `QLIKE`.

## 3. Empirical Stylized Facts (2009–2025 Sample)

| Ticker | Excess Kurtosis (Fisher) | Min Daily Return (%) | Max Daily Return (%) | Days $\Vert{}r_t\Vert{} > 10\%$ | Leverage $\text{Corr}(r_t, r_{t+1}^2)$ | $\mathbb{E}[r_{t+1}^2 \mid r_t < 0]$ | $\mathbb{E}[r_{t+1}^2 \mid r_t > 0]$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`^STOXX50E`** | 6.91 | -13.24% | +9.85% | 1 | -0.0840 | 1.9845 | 1.4347 |
| **`FTSEMIB.MI`** | 9.92 | -18.55% | +10.68% | 4 | -0.0788 | 2.7135 | 1.9823 |
| **`EURUSD=X`** | 2.49 | -3.31% | +3.40% | 0 | +0.0025 | 0.3110 | 0.3093 |

1. **Heavy Tails:** Positive excess kurtosis across all three series motivates **Student-t innovations** over Gaussian likelihoods.
2. **Volatility Clustering:** Raw returns $r_t$ show near-zero autocorrelation, whereas squared returns $r_t^2$ are clearly positively autocorrelated, with slow decay on the equity indices and a persistent plateau on `EURUSD=X`. This motivates **GARCH(1,1)** dynamics.
3. **Asymmetric Response:** On `^STOXX50E` and `FTSEMIB.MI`, average next-day squared returns are about 37–38% higher after negative return days than after positive ones, which motivates the asymmetric **GJR-GARCH** specification. `EURUSD=X` shows no such asymmetry (`0.311` vs `0.309`). These are descriptive comparisons without confidence intervals.

## 4. Phase 2: Walk-Forward Forecasting & Evaluation (2020–2025)

### Design
* **Test window:** `2020-01-03` to `2025-12-30`, 1,510 days per series (4,530 forecasts per model). Expanding window, first calibrated on 2009–2019.
* **GARCH(1,1)-t and GJR-GARCH(1,1)-t** (`arch`): constant mean, Student-t innovations, percentage returns (`rescale=False`). Parameters are re-estimated every 21 trading days (72 refits per series); between refits the conditional variance is filtered daily with fixed parameters. The forecast for day $t$ uses data through $t-1$ (asserted in code).
* **Two HAR-type baselines** (adapted from Corsi, 2009, who used intraday realized variance): expanding-window OLS with the same 21-day refit, on lagged daily, 5-day and 22-day means of a base series.
  * **`HAR-Parkinson`:** base series is the Parkinson High-Low variance estimator. A causal guard replaces implausible High/Low ranges and missing ranges with the squared return. Over the full sample it flags 27 days: 25 missing ranges (holidays and repaired days) and 2 implausible ranges (one on `EURUSD=X`, one on `^STOXX50E`), none in the test window. The guard constants (20 and 0.5) were chosen after inspecting the data.
  * **`HAR-SqRet`:** base series is the squared return. Like GARCH, it uses closes only and targets the same quantity.
* **Evaluation:** QLIKE (primary) and MSE against two proxies (squared return, Parkinson range), on the same scorable rows for every model within a series: 1,510 (`^STOXX50E`), 1,501 (`FTSEMIB.MI`), 1,503 (`EURUSD=X`). Loss differences come with 95% moving-block-bootstrap intervals (21-day blocks, 1,000 draws, seed 42), 72 in total (36 comparisons × 2 losses).

### Parameter Estimates (last refit, training data through early December 2025; no standard errors)

| Ticker | Model | $\hat\omega$ | $\hat\alpha$ | $\hat\gamma$ | $\hat\beta$ | $\hat\nu$ | Persistence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `^STOXX50E` | GARCH-t | 0.0341 | 0.1170 | – | 0.8687 | 5.56 | 0.9857 |
| `^STOXX50E` | GJR-t | 0.0367 | 0.0000 | 0.2233 | 0.8681 | 6.15 | 0.9798 |
| `FTSEMIB.MI` | GARCH-t | 0.0390 | 0.0941 | – | 0.8909 | 6.13 | 0.9851 |
| `FTSEMIB.MI` | GJR-t | 0.0462 | 0.0000 | 0.1595 | 0.8931 | 6.65 | 0.9728 |
| `EURUSD=X` | GARCH-t | 0.0009 | 0.0342 | – | 0.9631 | 7.49 | 0.9972 |
| `EURUSD=X` | GJR-t | 0.0007 | 0.0196 | 0.0192 | 0.9685 | 7.62 | 0.9977 |

On both equity indices $\hat\alpha$ sits on its lower bound, so the whole shock response is carried by $\hat\gamma$ and positive returns add nothing to next-day variance beyond the constant. Boundary estimates make standard inference unreliable, so these values are descriptive. On `EURUSD=X`, $\hat\gamma$ is about the size of $\hat\alpha$; the point estimates alone do not settle whether the asymmetry is real.

HAR-type coefficients (last refit):

| Ticker | Variant | $\hat\beta_0$ | $\hat\beta_d$ | $\hat\beta_w$ | $\hat\beta_m$ | Sum of $\hat\beta_d,\hat\beta_w,\hat\beta_m$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `^STOXX50E` | HAR-Parkinson | 0.2237 | 0.2440 | 0.4734 | 0.0777 | 0.7951 |
| `FTSEMIB.MI` | HAR-Parkinson | 0.3453 | 0.3894 | 0.2641 | 0.1119 | 0.7655 |
| `EURUSD=X` | HAR-Parkinson | 0.0384 | 0.0356 | 0.2870 | 0.5020 | 0.8246 |
| `^STOXX50E` | HAR-SqRet | 0.5544 | -0.1072 | 0.4754 | 0.3008 | 0.6690 |
| `FTSEMIB.MI` | HAR-SqRet | 0.9670 | 0.0040 | 0.3358 | 0.2423 | 0.5821 |
| `EURUSD=X` | HAR-SqRet | 0.1075 | -0.0057 | 0.0856 | 0.5695 | 0.6494 |

### Out-of-Sample Results

Mean QLIKE (lower is better):

| Ticker | Proxy | GARCH-t | GJR-t | HAR-Parkinson | HAR-SqRet |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `^STOXX50E` | squared return | 1.584 | 1.539 | 1.607 | 1.613 |
| `^STOXX50E` | Parkinson | 0.547 | 0.510 | 0.395 | 0.603 |
| `FTSEMIB.MI` | squared return | 1.548 | 1.506 | 1.562 | 1.605 |
| `FTSEMIB.MI` | Parkinson | 0.555 | 0.536 | 0.396 | 0.682 |
| `EURUSD=X` | squared return | 1.443 | 1.451 | 1.327 | 1.462 |
| `EURUSD=X` | Parkinson | 0.369 | 0.374 | 0.309 | 0.413 |

Paired QLIKE differences, mean [95% interval]; negative means the first model has the lower loss; **bold** = interval excludes zero (HAR-P = HAR-Parkinson, HAR-S = HAR-SqRet):

| Ticker | Proxy | GJR − GARCH | GJR − HAR-S | GARCH − HAR-S | HAR-P − HAR-S |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `^STOXX50E` | squared return | **−0.045** [−0.082, −0.008] | **−0.074** [−0.129, −0.023] | −0.029 [−0.061, +0.007] | −0.006 [−0.069, +0.071] |
| `^STOXX50E` | Parkinson | **−0.037** [−0.062, −0.014] | **−0.093** [−0.126, −0.058] | **−0.056** [−0.075, −0.032] | **−0.208** [−0.244, −0.172] |
| `FTSEMIB.MI` | squared return | **−0.042** [−0.079, −0.012] | **−0.099** [−0.151, −0.049] | **−0.057** [−0.093, −0.016] | −0.043 [−0.111, +0.037] |
| `FTSEMIB.MI` | Parkinson | −0.020 [−0.040, +0.0001] | **−0.146** [−0.185, −0.104] | **−0.126** [−0.158, −0.092] | **−0.286** [−0.329, −0.238] |
| `EURUSD=X` | squared return | +0.007 [−0.005, +0.027] | −0.011 [−0.037, +0.033] | −0.018 [−0.040, +0.014] | **−0.134** [−0.165, −0.102] |
| `EURUSD=X` | Parkinson | +0.005 [−0.008, +0.028] | −0.039 [−0.067, +0.008] | **−0.044** [−0.066, −0.014] | **−0.104** [−0.126, −0.078] |

The comparisons of `HAR-Parkinson` with the GARCH models are in the notebook (`paired_diff_df`). Under MSE, no GJR − GARCH difference is significant and the point estimates favour GARCH on the equity indices; `HAR-SqRet` does not differ significantly from the GARCH models, except on `EURUSD=X` with the Parkinson proxy, where both GARCH models have lower MSE.

### What the Results Do and Do Not Show
1. **GJR vs GARCH:** GJR has lower QLIKE on both equity indices, significantly so under the squared-return proxy and, for `^STOXX50E`, also under Parkinson (for `FTSEMIB.MI` the interval only just includes zero). No gain is detectable on `EURUSD=X`. This is consistent with the asymmetry found in Phase 1, but it does not carry over to MSE.
2. **Like-for-like comparison:** GARCH family vs `HAR-SqRet` (both use closes only and target the same quantity, so the comparison is neutral on both proxies). `HAR-SqRet` is never significantly better in QLIKE. GJR beats it significantly on both equity indices under both proxies, and GARCH does so in 4 of 6 cells; on `EURUSD=X` the GJR difference is not detectable.
3. **The `HAR-Parkinson` edge comes from its input, not its structure.** It has the lowest QLIKE in 4 of 6 cells, but it uses High/Low data and is fitted on the Parkinson proxy, so its wins on that proxy are circular. The informative case is squared returns on `EURUSD=X`: `HAR-Parkinson` beats `HAR-SqRet`, while `HAR-SqRet` does not beat GARCH. On the indices the differences against squared returns are not significant.

## 5. Phase 3: VaR Backtesting (2020–2025)

### Design
* **VaR definition:** one-day-ahead, left tail, at 95% and 99% ($p = 1-\alpha \in \{5\%, 1\%\}$), expressed as a return threshold in percent (a negative number). With a zero conditional mean and unit-variance Student-$t$ innovations:
  $$\text{VaR}_{t}(\alpha) = -\hat\sigma_t \cdot t_{\alpha}(\nu)\sqrt{\tfrac{\nu-2}{\nu}}$$
  An exception occurs when $r_t < \text{VaR}_t(\alpha)$. The forecast $\hat\sigma_t^2$ is the Phase 2 one, built on data through $t-1$.
* **Five specifications:** the four variance models of Phase 2 plus a model-free **Historical Simulation** benchmark (`HS 250d`): the empirical $(1-\alpha)$ quantile of the previous 250 returns, lagged one day and computed on the full clean sample so that 2020 starts without a cold-start gap.
* **Degrees of freedom $\nu$:** the Phase 2 forecasts store variances only, so `GARCH-t` and `GJR-t` use the $\hat\nu$ of their last refit (table in Section 4) and both HAR variants borrow the `GARCH-t` $\hat\nu$ of the same series. The last refit uses data through December 2025, so this $\nu$ is estimated ex post: the variance forecasts remain causal, the quantile multiplier does not. Across the range of the estimates ($\hat\nu$ from 5.56 to 7.62) the 99% multiplier moves by about −2.5% and the 95% multiplier by about +1.9%.
* **Evaluation sample:** the same scorable days for all five specifications: 1,510 (`^STOXX50E`), 1,501 (`FTSEMIB.MI`) and 1,503 (`EURUSD=X`), i.e. about 75 expected exceptions at 95% and about 15 at 99%. The code asserts identical rows, negative VaR values, 99% VaR below 95% VaR, a sane unit scale, and exception counts recomputed from scratch.
* **Tests:** Kupiec proportion-of-failures (unconditional coverage, $\chi^2(1)$, two-sided); Christoffersen first-order independence ($\chi^2(1)$, with $n_{11}$ the number of consecutive exceptions); and a **Basel-style traffic light**. The regulatory zones are defined for 250 days at 99%; here the same cumulative-binomial cut-offs (Green below 0.95, Yellow up to 0.9999, Red above) are applied by analogy to $N \approx 1,500$ and to both levels. The traffic light is one-sided: it flags too many exceptions, not too few.
* **Multiplicity:** 3 series × 2 levels × 5 specifications = 30 cells and 60 tests, with no multiple-testing adjustment.

### Exceptions

Observed exceptions per specification; (Y) = Yellow and (R) = Red traffic-light zone, no mark = Green.

| Ticker | Level | Expected | GARCH-t | GJR-t | HAR-Parkinson | HAR-SqRet | HS 250d |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `^STOXX50E` | 95% | 75.5 | 84 | 82 | 124 (R) | 69 | 86 |
| `^STOXX50E` | 99% | 15.1 | 24 (Y) | 20 | 42 (R) | 20 | 26 (Y) |
| `FTSEMIB.MI` | 95% | 75.0 | 81 | 75 | 114 (R) | 55 | 91 (Y) |
| `FTSEMIB.MI` | 99% | 15.0 | 26 (Y) | 27 (Y) | 40 (R) | 19 | 25 (Y) |
| `EURUSD=X` | 95% | 75.2 | 74 | 79 | 83 | 58 | 86 |
| `EURUSD=X` | 99% | 15.0 | 14 | 15 | 14 | 16 | 24 (Y) |

### Kupiec p-values (unconditional coverage)

**Bold** = rejected at the 5% level.

| Ticker | Level | GARCH-t | GJR-t | HAR-Parkinson | HAR-SqRet | HS 250d |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `^STOXX50E` | 95% | 0.324 | 0.449 | **1.4e-07** | 0.436 | 0.225 |
| `^STOXX50E` | 99% | **0.034** | 0.227 | **1.1e-08** | 0.227 | **0.011** |
| `FTSEMIB.MI` | 95% | 0.486 | 0.995 | **1.7e-05** | **0.013** | 0.067 |
| `FTSEMIB.MI` | 99% | **0.010** | **0.005** | **7.8e-08** | 0.320 | **0.018** |
| `EURUSD=X` | 95% | 0.891 | 0.651 | 0.361 | **0.035** | 0.209 |
| `EURUSD=X` | 99% | 0.787 | 0.994 | 0.787 | 0.803 | **0.032** |

### Christoffersen p-values (independence)

**Bold** = rejected at the 5% level; in brackets the number of consecutive exceptions $n_{11}$.

| Ticker | Level | GARCH-t | GJR-t | HAR-Parkinson | HAR-SqRet | HS 250d |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `^STOXX50E` | 95% | 0.285 (7) | 0.441 (3) | 0.063 (16) | **0.015** (8) | **9.7e-04** (13) |
| `^STOXX50E` | 99% | 0.395 (1) | 0.464 (0) | 0.869 (1) | **0.026** (2) | **4.2e-05** (5) |
| `FTSEMIB.MI` | 95% | 0.218 (7) | 0.111 (7) | 0.242 (12) | 0.197 (4) | **0.026** (11) |
| `FTSEMIB.MI` | 99% | 0.471 (1) | 0.509 (1) | 0.947 (1) | 0.238 (1) | **2.8e-05** (5) |
| `EURUSD=X` | 95% | 0.325 (2) | 0.531 (3) | 0.406 (3) | 0.337 (1) | 0.971 (5) |
| `EURUSD=X` | 99% | 0.608 (0) | 0.582 (0) | 0.608 (0) | 0.557 (0) | 0.377 (0) |

### What the Results Do and Do Not Show
1. **No specification is clean everywhere.** 12 of 30 cells are rejected by Kupiec and 6 of 30 by Christoffersen. Six rejections survive a Bonferroni threshold of $0.05/60 \approx 8\times10^{-4}$: `HAR-Parkinson` coverage on both indices at both levels, and Historical Simulation independence at 99% on both indices. The other 12 have p-values of about 0.001 or higher and, among 60 correlated tests, are individually weak evidence.
2. **GARCH-t and GJR-t.** Independence is never rejected (12 cells, $p$ from 0.11 to 0.61) and coverage is correct at 95% on every series. At 99% both indices show more exceptions than nominal (20–27 against about 15), rejected in 3 of 4 cells ($p$ between 0.005 and 0.034), while `EURUSD=X` sits at nominal (14–15). The gap between GJR (20) and GARCH (24) on `^STOXX50E` at 99% is within sampling noise, and on `FTSEMIB.MI` the order is reversed (27 against 26): the lower QLIKE of GJR in Phase 2 does not translate into a detectable coverage gain.
3. **`HAR-Parkinson` fails as a close-to-close VaR.** It is rejected by Kupiec on both indices at both levels (Red zone: 124 and 42 exceptions on `^STOXX50E`, 114 and 40 on `FTSEMIB.MI`) but passes on `EURUSD=X` (83 and 14). It forecasts range-based variance, so reading it as close-to-close variance is a mismatch. This is consistent with the range estimator omitting overnight gaps on the indices, where the gaps are large, and not on 24-hour FX; the explanation was not tested directly. Its Phase 2 QLIKE win was measured against the Parkinson proxy and does not carry over to VaR.
4. **`HAR-SqRet` shows two different problems.** At 95% it produces too few exceptions on `FTSEMIB.MI` (55) and `EURUSD=X` (58), rejected by Kupiec, which the one-sided traffic light does not flag; the cause was not identified. On `^STOXX50E` independence is rejected at both levels ($n_{11} = 8$ and $2$). There its net weight on yesterday's squared return, $\hat\beta_d + \hat\beta_w/5 + \hat\beta_m/22$, is about 0.002 (0.08 on `FTSEMIB.MI`), so the forecast hardly reacts to the previous day's shock.
5. **Historical Simulation (250d).** Kupiec rejects at 99% on all three series (24–26 exceptions against about 15), and independence is rejected on both indices at both levels. In the `^STOXX50E` trajectory plot (notebook, Phase 3) the March 2020 exceptions are followed by a long plateau while the crash stays inside the 250-day window (ghost effect), whereas the GJR VaR reaches about −19% and then normalises.
6. **Coverage and independence answer different questions, and one level can hide a problem.** `HAR-SqRet` is acceptable at 99% on `FTSEMIB.MI` and `EURUSD=X` and conservative at 95%; the GARCH family passes independence everywhere but under-covers the 99% tail on the indices; Historical Simulation can have a plausible exception count and still cluster. A Student-$t$ VaR with $\hat\nu$ around 6 therefore does not fully capture the extreme left tail of the two equity indices in this window.

## 6. Known Limitations

### Phases 1–2
* **2009 Sample Start:** The sample starts in January 2009 because 2008 `yfinance` data for `EURUSD=X` shows recurring spike-and-reversal values that are inconsistent with neighbouring prices (e.g., `2008-01-08`). The cause was not identified (a day/month inversion was tested and rejected). The sample therefore excludes the acute late-2008 phase of the Global Financial Crisis.
* **Different Information Sets:** `HAR-Parkinson` uses High/Low data that the other models do not see, and is fitted on one of the scoring proxies. Conclusions about the model structure rely on the `HAR-SqRet` comparison.
* **High/Low Quality:** the Phase 1 consistency check cannot detect an inflated High or Low when Open and Close stay inside the range. Two such ranges were found in the training sample and handled by an ad hoc guard with constants chosen after inspecting the data. HAR inputs also contain zero-variance days from holidays and repaired closes. Minor discrepancies below the $0.1\%$ tolerance remain in the free FX feed.
* **Single Test Window:** one 2020–2025 window that includes the March 2020 shock; no sub-period results. MSE on squared returns is very sensitive to a few extreme days.
* **Inference:** 72 bootstrap intervals with no multiple-testing adjustment; block length fixed at 21 days, not tuned. Parameter estimates have no standard errors, and $\hat\alpha$ is on its bound for GJR on both indices. The `HAR-SqRet` regressors are noisy, which may understate that model.
* **Data:** single vendor (Yahoo Finance). The five repaired days rely on an internal-consistency rule and were not cross-checked against an independent source. Data after December 2025 is not used.

### Phase 3
* **VaR only:** no Expected Shortfall backtest.
* **Ex-post $\nu$:** `GARCH-t` and `GJR-t` use the last-refit $\hat\nu$ for the whole 2020–2025 window and the HAR variants borrow the GARCH-t value (Section 5). The variance forecasts are causal; the quantile multiplier is not. The multiplier moves by about −2.5% (99%) and +1.9% (95%) across the observed range of $\hat\nu$; the effect on exception counts was not re-estimated. $\nu$ is also fixed within each series, and the conditional mean is set to zero.
* **Power and multiplicity:** with about 1,500 days and independent exceptions, a true exception rate of 1.5% at the 99% level is rejected by Kupiec only about 42% of the time (1.25%: about 15%); at the 95% level a true 6% is rejected about 41% of the time. Non-rejection does not prove correct tails. Conversely, 60 tests without adjustment produce rejections by chance: only six of the 18 rejections survive a Bonferroni threshold.
* **Evaluation sequence:** tests run on the scorable days (holidays, repaired days, post-gap days and zero-return days removed: at most 0.6% of days, none on `^STOXX50E`). A few consecutive-day pairs in the independence test are therefore not strictly adjacent, and removing zero-return days (which cannot be exceptions) is an outcome-dependent filter of negligible size.
* **Traffic light by analogy:** the Basel zones are regulatory for 250 days at 99%; here the same cumulative-binomial cut-offs are applied to longer samples and to 95% VaR. They are descriptive.
* **Untested explanations:** the overnight-gap reading of the `HAR-Parkinson` failure and the cause of the 95% under-exceedance of `HAR-SqRet` are hypotheses, not results.
* **Shared window:** Phase 3 uses the same 2020–2025 window already inspected in Phase 2, with no hold-out and no sub-period results; the independence rejections may be influenced by the March 2020 shock.

## 7. Roadmap & Next Steps
* **Phase 1:** completed. **Phase 2:** completed (see limitations). **Phase 3:** completed (see limitations).
* **Possible extensions, not started:** store $\nu$ at every refit so that the VaR multiplier is point-in-time; backtest Expected Shortfall; split the window to separate the 2020 shock from the rest; use data after December 2025 as a genuine hold-out once available.

## 8. Reproducibility
Install the requirements (including `arch` and `pyarrow`) and run `01_volatility_forecast.ipynb` with Restart & Run All. The first run downloads the data and freezes it under `data/`; later runs read the frozen snapshot.