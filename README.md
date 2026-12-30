# credit-risk

**Probability of Default (PD) scorecard and out-of-time validation.** Status: in progress. The data loader and the out-of-time split are built and tested. The scorecard and challenger models are not started.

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
- **Lending Club's own risk signals:** `grade` and `int_rate` are set at origination and are included as features. They reflect Lending Club's risk assessment, so the scorecard's results are also reported against a benchmark built only on them.
- **Schema:** The column set changed across years. Each vintage is mapped to a common schema, and the mapping is documented.
- **Not used:** Give Me Some Credit (no origination dates, so the out-of-time test would rest on a synthetic index). Home Credit Default Risk (dates are day offsets relative to each application, not calendar dates) is a possible later project.

## Out-of-time split (built)

Training uses loans issued 2008 to 2013. The out-of-time test uses loans issued 2014 to 2015. Loans issued in 2007 are dropped because their volume is small (251 loans).

| Split | Issue years | Rows | Bad rate (Charged Off) |
|---|---|---|---|
| Train | 2008 to 2013 | 172,737 | 12.43% |
| Test (out of time) | 2014 to 2015 | 445,423 | 14.45% |

The bad rate is higher in the test window than in training. This is a finding to test, not a result to hide. The stability checks (PSI) and the calibration checks planned in the out-of-time validation step will show whether the rise comes from changes in borrowers, in loan mix, or in the data itself.

## Primary model decision

The **WoE logistic scorecard is the primary model**, because its coefficients and bin cut-offs can be reviewed line by line, and because rule-based feature selection (IV thresholds, VIF limits) can be written down and tested. `grade` was removed by VIF rule. 

The gradient-boosted challenger is not a replacement. It measures what the scorecard gives up in lift on the same out-of-time test. If the lift gap is small, the scorecard stands. If it is large, the gap is reported and the choice is revisited with the reviewer, not decided silently.

## What this project is for: planned steps

1. **Data loading and cleaning** (built, `src/load_loans.py`, pandas): Read the file, keep the needed columns, parse dates, apply the term, status, and cutoff rules. Every filter is visible in one function.
2. **Leakage control** (`sql/` and `src/`): a feature snapshot date for each loan, and a rule that every feature uses only information available at origination. Missing-value handling (missing indicator plus imputation) and outlier treatment (winsorizing at fixed percentiles, fit on training data only) are documented.
3. **Exploratory analysis**: Default rate by vintage and by feature, the class-imbalance ratio, and the train/test split. Class imbalance is handled with class weights or threshold choice, and the choice is reported.
4. **Binning and Information Value**: Monotonic binning for numeric features, WoE encoding, and IV per feature. Features are kept or dropped by written rules, not by eye.
5. **Scorecard model**: Logistic regression with statsmodels for coefficients, standard errors, and p-values. Multicollinearity is checked with variance inflation factors. A regularized (L1 or L2) variant is compared to the unregularized fit.
6. **Challenger model**: Gradient-boosted trees with hyperparameters tuned by time-aware cross-validation. SHAP explains it and checks that its top drivers agree with the scorecard.
7. **Out-of-time validation**: Train on the 2008 to 2013 vintages, test on the 2014 to 2015 vintages (split built, see above). Report discrimination (KS, Gini, ROC-AUC), calibration (Brier score, decile lift, observed versus predicted default rate by vintage), and stability (Population Stability Index for features and scores). Confidence intervals come from bootstrapping across loans.
8. **Decision view**: Approval rate versus bad rate at candidate cut-offs. If expected loss is shown, LGD and EAD are labeled as assumptions, not estimates.
9. **Model documentation**: An SR 11-7-aligned memo covering data lineage, methodology, challenger benchmarks, known limitations, and a monitoring plan (which metrics, how often, and what triggers review).
10. **Tests**: Pytest checks for the leakage rule, the train-before-test date rule, WoE and IV against an independent calculation, and reproducibility under a fixed seed. Split tests exist and pass (no overlap, date order, resolved 36-month loans only, 2007 dropped).
11. **Optional, final: survival analysis.** Kaplan-Meier curves for time-to-default and a Cox model, using the same vintage split.

## Status

| Item | Status |
|---|---|
| Dataset chosen and recorded | Completed |
| Data loading and cleaning | Completed (covered by split tests) |
| Out-of-time split | Completed (4 tests pass) |
| Leakage control | Completed (feature list, timing notes, and training-only cleaning, all tested; the undated-field assumption is in Limits) |
| Exploratory analysis | Partial (vintage, missingness, and class balance done; per-feature rates come from binning, output still to paste) |
| Binning and IV | Completed (keep rule applied; 4 tests pass) |
| Scorecard model | Partial (fit, VIF check, and WoE tests pass; out-of-time scoring not started) |
| Challenger model | Not started |
| Out-of-time validation (metrics) | Not started |
| Decision view | Not started |
| Model documentation | Not started |
| Tests | Partial (split tests only) |
| Survival analysis (optional) | Not started |

An item is marked built only when its code runs and its tests pass.

## Layout (planned)

```
data/          raw and derived tables (gitignored)
sql/           one file per data-preparation step
src/           loading, split, binning, scorecard, challenger, validation code
notebooks/     exploratory analysis
tests/         Pytest suite (test_split.py)
docs/          model documentation memo
pytest.ini     Pytest settings (adds src/ to the import path)
```

## Limits

This project cannot show the following, and the model documentation will say so:

- **Population:** Unsecured personal loans only, and only 36-month terms, not card, mortgage, or auto books.
- **Rejected applicants:** The public data covers accepted loans. Rejected applications are in a separate, thinner file. Reject inference is therefore limited, and scorecard results are biased toward applicants who were already approved.
- **Selection:** Loans still late at the snapshot were dropped along with loans still current. Dropping them may understate defaults in the test window.
- **Data:** One dataset from one platform, over one economic period (2007 to 2015 issues after filtering).
- **Loss parameters:** LGD and EAD are synthetic or assumed, not observed.
- **Monitoring:** No real post-deployment monitoring data. The monitoring plan is a design, not a tested process.
- **Bureau score:** this copy of the data has no FICO score columns, although the dictionary lists them. The scorecard is built without a bureau score, which real lenders normally use.
- **Timing of some features:** the dictionary doesn't date `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, or `total_acc`. The model assumes they come from the credit pull at application. That assumption is checked before the model is final.

## Reproducing

From the repo root, in the `credit-risk` conda environment:

```
python src/make_split.py       # prints row counts and bad rates for each split
python -m pytest -v            # runs the split tests (about 75 seconds, since the full file loads each run)
```

The loader's own summary runs with `python src/load_loans.py`.

Seed: not applicable. The loader and the split are deterministic (filters and dates only), so no random seed is used. A seed will be added when the first randomized step (bootstrapping or cross-validation) is written.
