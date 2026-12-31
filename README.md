# credit-risk

**Probability of Default (PD) scorecard and out-of-time validation.** Status: in progress. The data pipeline, the scorecard, the gradient-boosted challenger, and the out-of-time validation are built. The decision view and the model documentation are not started.

Public data only. This project is not built on any employer's data or material.

## What this project is for

To show, with SQL and Python, that I can build and validate a consumer credit PD model the way a risk analyst would:

1. Prepare loan-level data without leaking future information into features.
2. Build an interpretable scorecard (Weight of Evidence logistic regression) and a gradient-boosted challenger.
3. Test both out of time, across loan vintages, not only on a random holdout.
4. Judge discrimination, calibration, and stability, and state what the model cannot support.
5. Document the model the way model-governance teams expect (SR 11-7 style).

## Dataset

**Lending Club accepted loans**, from a Kaggle copy. The file covers loans issued 2007 to 2018. This project keeps 36-month loans issued 2007 to 2015 (see Scope). Each loan has a real issue date (`issue_d`), which makes the vintage split a true calendar split.

- **Source:** Kaggle, user adarshsng, "Lending Club Loan Data" (https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv). The original Lending Club source is not named on the page.
- **Downloaded:** 2026-12-28. File: loan.csv (2,260,669 lines including header).
- **License:** Kaggle lists the database under the Open Database License (ODbL) and the contents under the Database Contents License (DbCL) v1.0 (http://opendatacommons.org/licenses/dbcl/1.0/). Attribution and share-alike obligations come from the ODbL. Underlying Lending Club terms: not verified.
- **Coverage after filtering:** issued 2007-06 to 2015-12, 618,411 loans.
- **Scope:** Only loans with a 36-month term and a resolved final status (Fully Paid, Charged Off, or Default) are kept. Loans still active or late at the snapshot are dropped. Loans issued after 2015-12-31 are dropped too. The latest last-payment date in the file is 2019-02-01, so every 36-month loan issued by that cutoff has finished its term. The outcome is the final loan status. Default does not occur among the kept loans, so the bad rate in practice is Charged Off.
- **Schema:** The column set changed across years. Each vintage is mapped to a common schema, and the mapping is documented.
- **Not used:** Give Me Some Credit (no origination dates, so the out-of-time test would rest on a synthetic index). Home Credit Default Risk (dates are day offsets relative to each application, not calendar dates) is a possible later project.

## Out-of-time split

Training uses loans issued 2008 to 2013. The out-of-time test uses loans issued 2014 to 2015. Loans issued in 2007 are dropped because their volume is small (251 loans).

| Split | Issue years | Rows | Bad rate (Charged Off) |
|---|---|---|---|
| Train | 2008 to 2013 | 172,737 | 12.43% |
| Test (out of time) | 2014 to 2015 | 445,423 | 14.45% |

The test window is dominated by 2015: those loans are 63% of the test rows. Bad rates rise from 10 to 11% in 2010 and 2011 to 13 to 15% in 2012 through 2015.

## Primary model decision

The **WoE logistic scorecard is the primary model**, because its coefficients and bin cut-offs can be reviewed line by line, and because rule-based feature selection (IV thresholds, VIF limits) can be written down and tested.

**Features:** eight features passed the keep rule (IV between 0.02 and 0.5), including `grade` (IV 0.23). `grade` was then removed by the VIF rule: its VIF was 7.6 against `int_rate`'s 7.9, and `grade` had the lower IV. That leaves seven features: `int_rate`, `annual_inc`, `dti`, `inq_last_6mths`, `revol_util`, `home_ownership`, and `purpose`. `emp_years` was dropped at IV 0.013. The rule was kept as written, although its missingness carried a signal (bad rate 18.2% when missing against 12.2% otherwise).

**Benchmark:** Lending Club's own pricing signal. Because `grade` left the scorecard, the benchmark is a one-feature model on `int_rate` alone. The earlier plan to report against both `grade` and `int_rate` is replaced by this.

**Challenger:** a gradient-boosted model on the same seven features, with raw numeric values and integer codes for the two categorical features. It is not a replacement. It measures what the scorecard gives up in lift on the same out-of-time test. If the lift gap is small, the scorecard stands. If it is large, the gap is reported and the choice is revisited with the reviewer, not decided silently.

## Method

- **Leakage control:** an origination-only feature list, each column's timing recorded, and a test that fails if a post-origination field enters it. Missing values get a 0/1 indicator for every numeric feature, and cleaning values (medians and 1st and 99th percentiles) are fit on training only. A missing or unseen value with no training bin gets a WoE of 0, which is the neutral value.
- **Binning and Information Value:** ten quantile bins for numeric features, one bin per level for categorical features (levels under 500 training loans merged into "other"), WoE with 0.5 smoothing, and a keep rule of IV between 0.02 and 0.5.
- **Scorecard:** logistic regression with statsmodels on training WoE values. All coefficients are negative, as the WoE convention predicts. VIF is below 1.5 for every feature after `grade` is removed.
- **Challenger tuning:** year-based cross-validation on training only. Each fold trains on earlier years and validates on the next one: 2008 to 2010 against 2011, 2008 to 2011 against 2012, and 2008 to 2012 against 2013. Early stopping is off, so the number of trees is the grid's `max_iter`. The chosen model is refit on all training years before the test is scored.
- **Bootstrap:** 1,000 resamples of the test loans with seed 42. Every model is scored on the same resampled loans, so the gaps are paired.

## Order of execution

1. **Loader and split:** loads the filtered loans and fixes the 2008-2013 / 2014-2015 split.
2. **Cleaning and features:** derives columns, fits cleaning on training, checks the leakage rule.
3. **Exploration and binning:** vintage and missingness checks, then IV keep decisions.
4. **Scorecard:** WoE logistic regression on training, with the VIF check.
5. **Validation:** out-of-time metrics, calibration, bootstrap intervals, Brier score, decile lift, PSI.
6. **Challenger:** gradient-boosted comparison on the same seven features, with year-based tuning, early stopping off, and SHAP drivers.
7. **Decision view:** approval rate against bad rate for the scorecard and the int_rate benchmark, tested.
8. **Model documentation:** SR 11-7-style memo in docs/model_documentation.md.
9. **Survival analysis (optional):** time to default, Aalen-Johansen cumulative default with early payoff as a competing event, and a cause-specific Cox model. Built and run.

## Out-of-time validation results

Fit on 2008 to 2013 loans. Scored on 2014 to 2015 loans, using the training WoE values only.

| Measure | Scorecard | Benchmark (int_rate) | Challenger |
|---|---|---|---|
| AUC (test) | 0.668 | 0.665 | 0.670 |
| Gini (test) | 0.335 | 0.331 | 0.341 |
| KS (test) | 0.243 | 0.245 | 0.248 |

- **Training AUC is 0.661** for the scorecard, below its test AUC of 0.668. The model does not lose discrimination out of time.
- **The scorecard adds about 0.002 AUC over `int_rate` alone.** The other six features add little beyond Lending Club's own pricing. The 95% interval for the gap is 0.001 to 0.003, and for KS it is −0.005 to 0.002, which includes zero. This is a finding to report, not a result to tune away.
- **The challenger is ahead of the scorecard by a small margin.** Challenger minus scorecard: AUC gap 0.003 (95% interval 0.002 to 0.003), KS gap 0.004 (0.003 to 0.007). Both intervals exclude zero, so the challenger ranks slightly better. The gap is small.
- **Challenger intervals:** AUC 0.670 (0.668 to 0.673), KS 0.248 (0.244 to 0.252).
- **SHAP drivers (mean absolute SHAP on 5,000 test loans):** `dti` and `inq_last_6mths` lead, followed by `revol_util`. `int_rate` has one of the smallest values, although it has the highest IV. The two rankings disagree, and that is reported here.
- **Brier score:** 0.1196 for the scorecard, against 0.1240 for a constant prediction at the training rate.
- **Decile lift (test):** bad rates fall steadily from the top decile (28.2%, lift 1.95) to the bottom decile (3.8%, lift 0.26). The ranking holds out of time.
- **Calibration is poor in the test window.** Predicted against observed bad rate: 2014 at 12.1% against 13.7%, and 2015 at 10.8% against 14.9%. The model predicts 4 points too low for 2015. The predicted rates average below the training rate, so the test loans look less risky on their features, yet they defaulted more often.
- **PSI of the score is 0.045**, below the 0.10 stability threshold. The test loans look like the training loans to the model. The calibration gap therefore comes from outcomes changing, not from the borrower mix. The data cannot say what changed.
- **PSI by feature:** `int_rate` is 0.105, a moderate shift that probably reflects Lending Club's pricing. `purpose` is 0.085. The other features are below 0.07. No feature is above the 0.25 major-shift threshold.

These results are a single run on one split.

## Status

| Item | Status |
|---|---|
| Dataset chosen and recorded | Completed |
| Data loading and cleaning | Completed (covered by split and clean tests) |
| Out-of-time split | Completed (4 tests pass) |
| Leakage control | Completed (feature list, timing notes, and training-only cleaning, all tested) |
| Exploratory analysis | Partial (vintage, missingness, and class balance done; per-feature rates come from binning) |
| Binning and IV | Completed (keep rule applied; 4 tests pass) |
| Scorecard model | Completed (fit, VIF check, and WoE tests pass) |
| Challenger model | Completed (gradient-boosted comparison, bootstrapped gaps, tests pass) |
| Out-of-time validation | Completed (metrics, calibration, and bootstrapped confidence intervals) |
| Decision view | Completed (approval table and four tests pass) |
| Model documentation | Completed (docs/model_documentation.md) |
| Tests | Completed (all components pass tests) |
| Survival analysis (optional) | Completed (survival tests pass) |
| Reproducibility | Completed (tests in test_reproducibility.py pass) |

An item is marked built only when its code runs and its tests pass.

## Layout

```
data/          raw and derived tables (gitignored)
sql/           one file per data-preparation step (not started)
src/           load_loans, make_split, clean, features, explore, binning, scorecard,
               validate, diagnostics, challenger, bootstrap, build_dataset, decision,
               survival, revo_util
notebooks/     exploratory analysis (not started)
tests/         Pytest suite (test_split, test_features, test_clean, test_binning,
               test_scorecard, test_challenger, test_decision, test_survival,
               test_reproducibility)
docs/          model documentation memo
pytest.ini     Pytest settings (adds src/ to the import path)
```

## Limits

This project cannot show the following, and the model documentation will say so:

- **Population:** unsecured personal loans only, and only 36-month terms, not card, mortgage, or auto books.
- **Bureau score:** this copy of the data has no FICO score columns, although the dictionary lists them. The scorecard is built without a bureau score, which real lenders normally use.
- **Rejected applicants:** the public data covers accepted loans. Rejected applications are in a separate, thinner file. Reject inference is therefore limited, and scorecard results are biased toward applicants who were already approved.
- **Selection:** loans still late at the snapshot were dropped along with loans still current. Dropping them may understate defaults in the test window.
- **Timing:** the dictionary does not date `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, or `total_acc`. The model assumes they come from the credit pull at application. That assumption is checked before the model is final.
- **Lending Club's own signal:** `int_rate` is Lending Club's risk pricing. The scorecard adds about 0.002 AUC over it, so the scorecard's value rests largely on that signal.
- **Calibration and drift:** the model under-predicts defaults in 2015 by about 4 points. The data cannot say why, so the monitoring plan must track calibration by vintage.
- **Missing and unseen values:** a missing or unseen value with no training bin gets a WoE of 0, which assumes average risk. That's a judgment call, and it affects a small number of loans.
- **Data:** one dataset from one platform, over one economic period (2007 to 2015 issues after filtering).
- **Loss parameters:** LGD and EAD are synthetic or assumed, not observed.
- **Monitoring:** no real post-deployment monitoring data. The monitoring plan is a design, not a tested process.
- **Dependence:** the bootstrap treats loans as independent, but loans from the same month share economic conditions, so the intervals are optimistic.
- **Overfitting in tuning:** more trees hurt at depth 5 in year-based validation, so the chosen challenger is shallow and slow-learning.
- **SHAP disagreement:** `int_rate` has the highest IV but among the smallest SHAP values, so the two rankings don't match. This is reported, not resolved.
- **Survival timing:** the file records last payment, not charge-off, so time to default is understated. Early payoff is treated as a competing event, not censoring, because early payoffs are low-risk loans.
- **Revolving utilisation:** revol_util is strongly predictive on its own in both models. After adjustment, the scorecard keeps a negative, significant coefficient. In the cause-specific Cox model the adjusted coefficient is near zero and not significant. The cause is that revol_util also predicts early payoff, which the Cox model treats as censoring. The scorecard is the primary model, so the Cox result is reported as a secondary check.

## Reproducing

From the repo root, in the `credit-risk` conda environment, in this order:

```
python src/load_loans.py       # loader summary
python src/make_split.py       # train and test rows and bad rates
python src/build_dataset.py    # cleaned tables and what the cleaning changed
python src/explore.py          # vintage, missingness, and class balance
python src/binning.py          # IV and keep decision per feature
python src/scorecard.py        # logistic regression summary and VIF
python src/validate.py         # out-of-time metrics and calibration
python src/challenger.py       # tuning, test scores, and SHAP drivers
python src/bootstrap.py        # bootstrap intervals for all models
python src/diagnostics.py      # Brier score, decile lift, and PSI
python src/decision.py         # approval rate against bad rate for the scorecard and benchmark after python src/diagnostics.py
python src/survival.py         # time to default and cumulative default
python src/revol_util_check.py # revol_util alone and early payoff
python -m pytest -v            # all tests
```

Seed 42 is used for the bootstrap resamples, the challenger's SHAP sample, and the challenger model. The other steps are deterministic.