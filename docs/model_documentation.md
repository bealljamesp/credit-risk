# Model documentation: consumer credit PD scorecard

**Status:** Draft for review. Portfolio project, not a production model.
**Owner:** James Beall
**Prepared:** 2026-12-30
**Repository:** bealljamesp/credit-risk

## 1. Summary and purpose

This model estimates the probability that a 36-month unsecured personal loan will be charged off, using only information known at origination. It is built on the public Lending Club accepted-loans file and is intended to show how a PD scorecard can be built, validated out of time, and documented. It is not for pricing, approval or capital decisions on any real book.

The primary model is a Weight of Evidence (WoE) logistic regression scorecard with seven features. Two comparisons are reported alongside it: a one-feature benchmark on `int_rate` (Lending Club's own pricing signal) and a gradient-boosted challenger on the same seven features.

Headline results on 2014 to 2015 test loans:

- The scorecard has AUC 0.668 and KS 0.243. The `int_rate` benchmark has AUC 0.665 and KS 0.245.
- The scorecard adds about 0.002 AUC over `int_rate` alone. The gap is statistically distinguishable from zero on AUC, and not on KS.
- The gradient-boosted challenger has AUC 0.670 and KS 0.248. It is slightly ahead of the scorecard, by about 0.003 AUC.
- Calibration is poor in the test window. The model under-predicts defaults by about 4 points in 2015.

## 2. Data lineage

**Source.** Kaggle, user adarshsng, "Lending Club Loan Data" (loan.csv, 2,260,669 lines including header, downloaded 2026-12-28). The Kaggle page does not name the original Lending Club source. Kaggle lists the database under the Open Database License (ODbL) and the contents under the Database Contents License v1.0. Underlying Lending Club terms have not been verified.

**Filters:** 36-month term, final status of Fully Paid, Charged Off or Default, and issue date on or before 2015-12-31. The row count was not recorded at each step. The file starts at 2,260,668 loans, and the filtered set has 618,411.

The snapshot's latest last-payment date is 2019-02-01, so every kept loan has finished its term. Loans still current or late at the snapshot are excluded. Default does not occur among the kept loans, so the bad outcome in practice is Charged Off.

Of the 618,411 kept loans, 532,540 are Fully Paid and 85,871 are Charged Off.

**Split.** The split is by issue date, not random.

| Split | Issue years | Rows | Bad rate |
|---|---|---|---|
| Train | 2008 to 2013 | 172,737 | 12.43% |
| Test (out of time) | 2014 to 2015 | 445,423 | 14.45% |

Loans issued in 2007 (251 rows) are dropped. The test window is dominated by 2015, which makes up 63% of the test rows.

**Schema.** The column set changes across vintages. Each vintage is mapped to a common schema, and the mapping is documented in the repository. Origination timing for each feature is recorded in `src/features.py`. Five credit-pull fields (`open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`) are not dated in the data dictionary. The model assumes they come from the credit pull at application. That assumption is not verified.

## 3. Methodology

### 3.1 Feature selection

Features must pass origination-only checks, an Information Value (IV) keep rule, and a Variance Inflation Factor (VIF) rule.

- **Origination-only:** a test fails if any post-origination field enters the feature list, including by prefix (`hardship_`, `settlement_`, `debt_settlement_`).
- **IV keep rule:** a feature is kept if IV is between 0.02 and 0.5. Above 0.5 would be flagged for leakage review. No feature exceeded 0.5.
- **VIF rule:** any feature with VIF above 5 is resolved by dropping the feature with the lower IV. `grade` (IV 0.23, VIF 7.6) was dropped against `int_rate` (VIF 7.9). After the drop, every VIF is below 1.5.

`emp_years` was dropped at IV 0.013. Its missingness carried a signal (bad rate 18.2% when missing against 12.2% otherwise). The IV rule was applied as written, so the missingness signal was not used.

The final features are `int_rate`, `annual_inc`, `dti`, `inq_last_6mths`, `revol_util` (numeric), and `home_ownership`, `purpose` (categorical).

### 3.2 Cleaning and binning

- **Missing values:** every numeric feature gets a 0/1 indicator. Missing values are filled with the training median, and values are clipped to the training 1st and 99th percentiles. All of these are fit on training only.
- **Numeric binning:** ten quantile bins, with missing values in their own bin.
- **Categorical binning:** one bin per level. Levels with fewer than 500 training loans are merged into "other".
- **WoE:** computed with 0.5 smoothing on the counts.
- **Unseen values:** a missing or unseen value with no training bin gets WoE 0, the neutral value. This assumes average risk and affects a small number of loans.

### 3.3 Scorecard

Logistic regression (statsmodels) on the training WoE values. Final coefficients:

| Feature | Coefficient | p-value |
|---|---|---|
| Intercept | −1.9541 | 0.000 |
| `int_rate` | −0.8075 | 0.000 |
| `annual_inc` | −0.7935 | 0.000 |
| `dti` | −0.4788 | 0.000 |
| `inq_last_6mths` | −0.7298 | 0.000 |
| `revol_util` | −0.2121 | 0.000 |
| `home_ownership` | −0.2578 | 0.000 |
| `purpose` | −0.7029 | 0.000 |

All coefficients are negative, as the WoE convention predicts. Pseudo R² is 0.048. Largest VIF is 1.41 (`int_rate`).

### 3.4 Challenger

A gradient-boosted classifier (scikit-learn `HistGradientBoostingClassifier`) on the same seven features. Numeric features are used as raw values, and missing values are handled natively by the trees. Categorical features are integer codes from the scorecard's bins.

- **Tuning:** year-based cross-validation on training only. Each fold trains on earlier years and validates on the next: 2008 to 2010 against 2011, 2008 to 2011 against 2012, and 2008 to 2012 against 2013. Mean validation AUC is used to choose among eight settings.
- **Chosen setting:** learning rate 0.05, maximum depth 3, 100 trees, early stopping off.
- **Why early stopping is off:** with early stopping on, both 100 and 300 trees stopped at 84, so the grid's tree count had no effect. Early stopping also uses a random holdout from the training years, which is not time-ordered. Turning it off makes the tuning year-based throughout.
- **Overfitting:** at depth 5, validation AUC falls as trees are added (for example, 0.6565 at 100 trees against 0.6469 at 300 at learning rate 0.05). The chosen setting is the shallow, slow-learning one.

## 4. Validation

### 4.1 Discrimination

Test window 2014 to 2015. Bootstrap intervals use 1,000 resamples of the test loans with seed 42. Every model is scored on the same resampled loans.

| Measure | Scorecard | Benchmark (`int_rate`) | Challenger |
|---|---|---|---|
| AUC | 0.6676 [0.6654, 0.6698] | 0.6654 [0.6633, 0.6675] | 0.6703 [0.6682, 0.6725] |
| Gini | 0.3352 | 0.3309 | 0.3406 |
| KS | 0.2431 [0.2394, 0.2476] | 0.2451 [0.2415, 0.2490] | 0.2475 [0.2440, 0.2520] |

Training AUC for the scorecard is 0.6614, below its test AUC of 0.6676. The model does not lose discrimination out of time.

Paired gaps (same resampled loans):

| Gap | Estimate | 95% interval |
|---|---|---|
| Scorecard minus benchmark, AUC | 0.0022 | [0.0009, 0.0034] |
| Scorecard minus benchmark, KS | −0.0020 | [−0.0050, 0.0016] |
| Challenger minus scorecard, AUC | 0.0027 | [0.0023, 0.0032] |
| Challenger minus scorecard, KS | 0.0044 | [0.0028, 0.0066] |

The scorecard's AUC advantage over `int_rate` is statistically distinguishable from zero but very small. The KS difference is not. The challenger's advantage over the scorecard is also small, and is reported rather than acted on.

### 4.2 Calibration

Calibration is poor in the test window.

| Year | Predicted bad rate | Observed bad rate |
|---|---|---|
| 2014 | 12.05% | 13.73% |
| 2015 | 10.75% | 14.87% |

The model under-predicts defaults by about 1.7 points in 2014 and about 4.1 points in 2015. The predicted rates average below the training rate, while the test loans defaulted more often.

Brier score is 0.1196 for the scorecard, against 0.1240 for a constant prediction at the training rate, so the model is better than a constant. It is still miscalibrated in the test window.

### 4.3 Ranking

Decile lift on the test set: the top decile has a bad rate of 28.2% (lift 1.95), and the bottom decile has 3.8% (lift 0.26). Bad rates fall steadily across deciles.

### 4.4 Stability

Population Stability Index (PSI), comparing test to training:

| Measure | PSI | Reading |
|---|---|---|
| Score | 0.045 | Stable (below 0.10) |
| `int_rate` | 0.105 | Moderate (0.10 to 0.25) |
| `purpose` | 0.085 | Stable |
| `dti` | 0.063 | Stable |
| Other features | below 0.07 | Stable |

No feature exceeded the 0.25 major-shift threshold. The score's PSI is low, so the test loans look like the training loans to the model. The calibration gap therefore points to a change in outcomes rather than in the borrower mix. The data cannot say what changed.

### 4.5 Decision view

Approving the lowest-risk share of test loans, ranked by predicted PD:

| Approval rate | PD cut-off | Bad rate approved (scorecard) | Bads declined (scorecard) | Bad rate approved (benchmark) |
|---|---|---|---|---|
| 10% | 4.28% | 3.77% | 97.4% | 4.56% |
| 30% | 7.21% | 6.32% | 86.9% | 6.39% |
| 50% | 10.01% | 8.49% | 70.6% | 8.52% |
| 70% | 13.53% | 10.54% | 48.9% | 10.78% |
| 90% | 20.02% | 12.92% | 19.5% | 13.03% |

The scorecard's approved bad rate is lower than the benchmark's by 0.1 to 0.8 points at most approval rates. At 40% and 50% the two are level. The PD cut-offs are model predictions and inherit the 2015 under-prediction, so realised bad rates should be used for decisions.

## 5. Benchmarks and comparisons

- **Benchmark (`int_rate` alone):** a one-feature logistic model. It is the comparison that matters most, because `int_rate` is Lending Club's own pricing signal. The scorecard's value rests largely on that signal.
- **Challenger (gradient-boosted):** slightly better than the scorecard on AUC and KS. The gap is small, and interpretability is lower. On this data the scorecard is retained as the primary model, because the challenger's gain does not justify the loss of line-by-line review.
- **Feature drivers:** SHAP values on 5,000 test loans rank `dti` (0.51), `inq_last_6mths` (0.40) and `revol_util` (0.11) highest. `int_rate` ranks among the lowest (0.02), even though it has the highest IV. This disagreement is reported, not resolved.

## 6. Known limitations

- **Population:** unsecured personal loans only, 36-month terms only. Not card, mortgage or auto.
- **No bureau score:** this copy of the data has no FICO columns, although the dictionary lists them. Lenders normally use a bureau score.
- **Rejected applicants:** the file covers accepted loans only. Reject inference is limited, and results are biased toward applicants who were already approved.
- **Selection:** loans still late at the snapshot are dropped along with current loans. Dropping them may understate defaults in the test window.
- **Timing:** five credit-pull fields are undated. The origination-only assumption for them is not verified.
- **Lending Club's pricing:** `int_rate` is risk-based pricing set by the platform. The scorecard's lift over it is small.
- **Calibration and drift:** the model under-predicts defaults in 2015 by about 4 points. The cause is not identified.
- **Missing and unseen values:** WoE 0 assumes average risk. This is a judgment call.
- **Data:** one platform, one economic period (issues 2007 to 2015).
- **Loss parameters:** LGD and EAD are not modelled. The decision view reports bad rates, not expected loss.
- **Dependence in intervals:** the bootstrap treats loans as independent. Loans from the same month share economic conditions, so the intervals are optimistic.
- **No live monitoring:** the monitoring plan below is a design, not a tested process.

## 7. Monitoring plan

This plan is a design. Thresholds marked *proposed* are not derived from the data and need agreement before use.

| Metric | Frequency | Threshold | Action |
|---|---|---|---|
| Score PSI against training | Monthly | 0.10 (moderate), 0.25 (major) | Investigate at 0.10, review at 0.25. Thresholds from the standard PSI convention. |
| Feature PSI against training | Monthly | 0.10 and 0.25 | Same as score PSI, per feature. |
| Calibration by vintage (predicted against observed bad rate) | Quarterly, once a vintage has matured | Gap of 2 points (*proposed*) | Recalibrate or review. The 2015 gap of about 4 points would have triggered review. |
| Test AUC on resolved vintages | Quarterly | Drop of 0.01 from 0.668 (*proposed*) | Review model ranking. |
| Decile lift (top against bottom decile) | Quarterly | Top-decile bad rate falls below 2× the overall rate (*proposed*) | Review ranking. |
| Bad rate by approval band (decision view) | Quarterly | Realised bad rate exceeds the predicted PD cut-off by 2 points (*proposed*) | Review cut-offs. |

Two practical points. Loans take up to three years to resolve, so outcome-based metrics lag the origination data they describe. Calibration should be read by vintage, because the 2015 gap is the clearest reason for doing so.

## 8. Open items

1. **Cause of the 2015 calibration gap.** The data cannot say whether outcomes changed, the platform's collections or charge-off practice changed, or the feature set missed something. This is the most important open item.
2. **SHAP disagreement on `int_rate`.** Its IV is the highest but its SHAP value is among the lowest. It needs a check on overlap with `dti`, `revol_util` and `inq_last_6mths`, and on whether the trees use the features differently from the scorecard.
3. **Credit-pull timing.** The five undated fields are assumed to be known at application. Verifying this against another source would close the gap.
4. **Missing and unseen WoE.** The neutral WoE of 0 is a judgment call. A sensitivity check on its effect would show how many loans depend on it.
5. **Interval dependence.** The bootstrap treats loans as independent. A block bootstrap by issue month would give wider and more honest intervals.
6. **Underlying Lending Club terms.** Not verified. The Kaggle license is recorded, but reuse terms of the source data need checking before any public claim.
7. **Expected loss.** Not modelled. The decision view reports bad rates only. Adding it requires LGD and EAD, which are assumptions and would need labelling as such.

## 9. Review and sign-off

Not applicable. This is a portfolio project with no approving body. The review would normally be by a second-line model-risk function, and this document is written so that review could be run against it.
