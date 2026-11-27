# Project 04: Credit Risk

## Protocol developed before the code

## 1. Default definition

The loans chosen for the default are the one whose status is: 'Charged Off' or 'Default' while the ones having a 'Fully Paid' status are chosen to be the good loans.
From the dataset we are excluding the following statuses: 'Current', 'In Grace Period' and 'Late' because their final outcome is not yet observed and loans out of the credit policy pre-2010.

## 2. Time window and Data split

Data from 2007 to 2015 will be used as the train set and the interval of time between 2016-2018 is the Out-of-time test set.
The split is made from the issue date feature: issue_d <= 2015-12-01 for the train set and issue_d > 2015-12-01 for the test set.

## 3. Whitelist of features

The so called whitelist of features is chosen by using only the features known at the initial date (t0):
loan_amnt, term, int_rate, installment, grade, sub_grade, delinq_2yrs, earliest_cr_line (transformed in credit_history_months) initial_list_status, disbursement_method, emp_length, home_ownership, annual_inc, verification_status, purpose, addr_state, dti, application_type, inq_last_6mths, open_acc, pub_rec, revol_bal, revol_util, total_acc, mort_acc, pub_rec_bankruptcies, tax_liens, collections_12_mths_ex_med, acc_now_delinq.
Metadata: issue_d
Target: loan_status
The features excluded are part of one of the following three families:
- Post-origination servicing & payment variables (total_pymnt, out_prncp, recoveries, last_pymnt_d, last_credit_pull_d, etc.): excluded for target leakage ($t > t_0$)
- Hardship & debt settlement flags (hardship_*, settlement_*): excluded because activated after the onset of repayment difficulties ($t > t_0$)
- Sparse joint-application columns (sec_app_*, *_joint) & unstructured text/IDs (id, emp_title, desc, title, url, zip_code): excluded for $>95\%$ of structural NaNs or free textual cardinality

## 4. Metrics

For evaluation of results will be used metrics of:
- Ranking
    - GINI (measures the model's capacity to order the debtors from less risky to the most risky)
    - KS (maximum vertical distance between the empirical distribution functions of the scores for the good and the bad loans)
- Calibration
    - Average Probability of Default vs Observed Default Rate
    - Calibration Curve
    - Brier score
- Drift
    - Population Stability Index (PSI) (compare the distribution of the test population (OOT) vs the distribution of the train population)
    Thresholds: PSI < 0.10 : stable;  0.10 <= PSI < 0.25: moderate drift to be monitored; PSI >= 0.25 significant structural shift

## 5. Ex-Ante Gini Expectation

My expectation on the GINI value is a positive outcome (around 0.6), the quality of the dataset lays the groundwork for a good result

## 6. Modeling parameters (declared before fitting)

Quantile binning with n_bins = 10; Laplace smoothing 0.5; IV selection threshold 0.02 (Train only); L2-regularized logistic regression with C = 1.0, class_weight = None.