# Project 04 — Credit Risk PD Scorecard (Out-of-Time Validation)

> **Status: Work in Progress (WIP — Phases 1–2 & Baseline Complete)**
> This repository implements an interpretable Probability of Default (PD) scorecard on consumer loans under strict model-validation hygiene: ex-ante protocol, origination-only feature whitelist, chronological out-of-time (OOT) split, and joint evaluation of discrimination and calibration.

---

## 1. Project Roadmap

- [x] **Phase 1 — Data Architecture & Protocol (`01_credit_risk.ipynb`, Phase 1):** Frozen protocol (`protocol.md`), raw waterfall reconciliation, 29-feature origination whitelist, chronological OOT split (`2007–2015` vs. `2016–2018`).
- [x] **Phase 2 — Credit Portfolio EDA (`01_credit_risk.ipynb`, Phase 2):** Vintage default-rate drift, grade/term monotonicity & intra-grade shift audit, missingness policy.
- [x] **Baseline Modeling (`01_credit_risk.ipynb`, Phase 3 Baseline):** Train-only WoE/IV engine, univariate IV screening, two regularized logistic benchmarks (`Baseline_A_Full_IV` vs. `Baseline_B_No_LC_Rating`).
- [ ] **Phase 3/4 (Next):** Multicollinearity & VIF pruning, monotonic binning audit, calibration curves & recalibration analysis, Population Stability Index (PSI), and vintage-by-vintage validation.
- [ ] **Phase 5 (Next):** Scorecard points scaling, final model documentation, and executive summary.

---

## 2. Design Principles & Anti-Leakage Protocol

All structural choices were frozen in `protocol.md` prior to inspecting target statistics:
1. **Strict Origination Whitelist (29 features):** Only variables known at loan origination ($t_0$) enter $X$. All post-origination servicing, payment, recovery, hardship, and settlement fields are excluded by construction. `earliest_cr_line` is converted into point-in-time `credit_history_months` relative to `issue_d`.
2. **Unresolved-Loan Exclusion & Full Reconciliation:** From `2,260,668` raw Lending Club contracts (`2007-06` to `2018-12`, `145` columns), active loans (`954,281`) and legacy out-of-policy contracts (`2,749`) are excluded because their outcome is not yet known, leaving **`1,303,638` resolved loans** (`1,041,952` `Fully Paid` = `0`; `261,686` `Charged Off`/`Default` = `1`; overall default rate **20.07%**).
3. **Chronological Out-of-Time Split:** Zero temporal overlap (`max(Train issue_d) < min(Test OOT issue_d)`):
   - **Train (`2007-06` to `2015-12`):** `822,826` loans | `151,667` defaults | **18.43%** default rate (`final_table`).
   - **Test OOT (`2016-01` to `2018-12`):** `480,812` loans | `110,019` defaults | **22.88%** default rate (`final_table`).
4. **Explicit Parameters & Missingness Policy:** Quantile binning (`n_bins = 10`), Laplace smoothing (`0.5`), and WoE maps are fitted strictly on Train. Missing values receive a dedicated `'Missing'` bin; any unseen category or OOT-only missing value (e.g., `1` missing value in `inq_last_6mths` in Test OOT) maps deterministically to neutral $\text{WoE} = 0.0$.

---

## 3. Key Findings (EDA & Out-of-Time Baseline)

### Vintage Default Rate Drift (`vintage_summary`, `grade_comparison`)

* **Macro / Vintage Drift:** Resolved default rates rise from **12.60%** (2009) to **20.16%** (2015), peaking at **24.27%** (2016) and **22.90%** (2017), before dropping to **14.73%** in 2018 (`47,191` resolved loans)—consistent with right-censoring/seasoning of early-prepaid contracts at the snapshot date.
* **Intra-Grade Level Shift:** Default rates remain strictly monotonic from Grade A to G in both Train (**5.56% → 46.81%**) and Test OOT (**7.04% → 53.92%**). Because grade mix is relatively stable while every individual grade experiences higher default rates in Test OOT (**+1.48 pp** in A up to **+8.16 pp** in F), the **+4.45 pp** OOT default-rate increase is primarily driven by intra-grade level drift rather than composition shift.

### Out-of-Time Logistic Baselines (`iv_summary`, `baseline_metrics`, `coef_summary`)

Using $\text{IV} \ge 0.02$ on Train selects **13 features** (`cols_full`). To test the reliance on Lending Club's internal credit assessment (**Hypothesis H2**), a second benchmark (`Baseline_B_No_LC_Rating`, **10 features**) explicitly excludes `{sub_grade, grade, int_rate}`. Both models use `LogisticRegression(l1_ratio=0, C=1.0, solver="lbfgs", max_iter=1000, class_weight=None, random_state=42)`.

| Model | Evaluation Split | N Loans | Observed DR | Mean Pred PD | Cal Gap (pp) | ROC-AUC | Gini | KS | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline_A_Full_IV` (13 feat.) | Train (2007–2015) | 822,826 | 18.43% | 18.43% | +0.002 | 0.7133 | 0.4267 | 0.3099 | 0.1365 |
| `Baseline_A_Full_IV` (13 feat.) | **Test OOT (2016–2018)** | 480,812 | **22.88%** | **18.32%** | **-4.562** | **0.6972** | **0.3945** | **0.2852** | **0.1636** |
| `Baseline_B_No_LC_Rating` (10 feat.) | Train (2007–2015) | 822,826 | 18.43% | 18.44% | +0.008 | 0.6780 | 0.3560 | 0.2594 | 0.1403 |
| `Baseline_B_No_LC_Rating` (10 feat.) | **Test OOT (2016–2018)** | 480,812 | **22.88%** | **17.62%** | **-5.262** | **0.6573** | **0.3146** | **0.2266** | **0.1696** |

* **Ex-Ante Expectation vs. Observed Results:** `protocol.md` recorded an ex-ante expectation of **~0.60 Gini**. On **Test OOT (2016–2018)**, `Baseline_A_Full_IV` reaches **Gini = 0.3945** and `Baseline_B_No_LC_Rating` reaches **Gini = 0.3146**. The ex-ante expectation was too optimistic. The gap is consistent with the exclusion of all post-origination information and with limited discriminatory power of origination-only variables; neither explanation was tested here.
* **H1 (Calibration Drift):** In-sample calibration is tight (`<0.01 pp`), but OOT mean predicted PD underestimates realized defaults by **-4.56 pp** (Baseline A) and **-5.26 pp** (Baseline B), while Gini degrades by **3.22 pp** and **4.14 pp**: rank-ordering held up better than calibration. The gap is consistent with a level shift in default rates: reweighting Test grade-level default rates to the Train grade mix gives **22.86%** vs. **22.88%** observed, so the **+4.45 pp** increase is almost entirely within-grade. It cannot, however, be separated from differences in loan seasoning across vintages (see Known Limitations).
* **H2 (Internal Rating Dependency):** Removing `{sub_grade, grade, int_rate}` lowers Test OOT Gini by **-7.99 pp** (`0.3945 → 0.3146`). This likely understates the dependency on Lending Club's pricing: `installment`, `loan_amnt` and `term` remain in `Baseline_B` and jointly determine `int_rate` through the annuity formula. `Baseline_B` removes the explicit rating fields, not all Lending Club pricing information. A variant without `installment` is planned.
* **H3 (Out-of-Time Stability):** Train-to-Test OOT Gini degradation is **-3.22 pp** for Baseline A and **-4.14 pp** for Baseline B.

---

## 4. Known Limitations (Current WIP Stage)

1. **Multicollinearity & Sign Flips:** In `Baseline_A_Full_IV`, co-including `sub_grade` (`-1.010`), `grade` (`-0.015`), and `int_rate` (`+0.294`) causes sign reversals on `int_rate` and `revol_util` (`+0.120`). Even in `Baseline_B_No_LC_Rating`, `loan_amnt` (`+0.104`) shows a mild sign flip alongside `installment` (`-0.363`) and `term` (`-0.997`), which also jointly encode `int_rate` through the annuity formula. Collinearity pruning (VIF) is scheduled for future development.
2. **Unconstrained Quantile Binning:** Numeric features currently use 10-bin quantile cuts without monotonic WoE enforcement or minimum bin-size merging.
3. **Resolved-Outcome Target and Vintage Seasoning:** The target is "resolved by the dataset snapshot", not "default within a fixed window". Vintages therefore differ in seasoning (e.g., 60-month loans originated in 2014–2015 are partly unresolved even in Train), and dropping unresolved loans selects toward early-resolving contracts. Vintage default rates, the Train-to-Test increase and the calibration gap may mix genuine level drift with this effect. A vintage × term analysis and a fixed-window default definition are planned.
4. **2018 Cohort Right-Censoring:** Because unresolved loans are dropped, the 2018 resolved cohort (`14.73%` DR) is affected by early-prepayment selection bias; vintage-level OOT diagnostics (2016 vs. 2017 vs. 2018) will be separated explicitly in Week 11.
5. **No Recalibration or PSI Yet:** Calibration plots, Hosmer-Lemeshow / bin-level reliability, and feature/score PSI are not yet implemented.
6. **Scope Boundaries:** LGD, EAD, IFRS 9 lifetime staging, and production deployment mechanics are intentionally out of scope.