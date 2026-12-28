# credit-risk

**Probability of Default (PD) scorecard and out-of-time validation.** Status: planning. No code is in this repo yet.

Public data only. This project is not built on any employer's data or material.

## What this project is for

To show, with SQL and Python, that I can build and validate a consumer credit PD model the way a risk analyst would:

1. Prepare loan-level data without leaking future information into features.
2. Build an interpretable scorecard (Weight of Evidence logistic regression) and a gradient-boosted challenger.
3. Test both out of time, across loan vintages, not only on a random holdout.
4. Judge discrimination, calibration, and stability, and state what the model cannot support.
5. Document the model the way model-governance teams expect (SR 11-7 style).

## Dataset

**Lending Club accepted loans** (public release, issued 2007 to 2018). Each loan has a real issue date (`issue_d`), which makes the vintage split a true calendar split.
- **Source:** Kaggle, user adarshsng, "Lending Club Loan Data" (https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv). The original Lending Club source is not named on the page.
- **Downloaded:** 2026-12-28. File: loan.csv (2,260,669 lines including header).
- **License:** Kaggle lists the database under the Open Database License (ODbL) and the contents under the Database Contents License (DbCL) v1.0 (http://opendatacommons.org/licenses/dbcl/1.0/). Attribution and share-alike obligations come from the ODbL. Underlying Lending Club terms: not verified. 
- **Coverage:** to be confirmed from issue_d after loading. The source page says 2007–2015; the file's line count suggests a larger range.
- **Scope:** resolved loans only (Fully Paid versus Charged Off or Default). Loans still active are dropped. The outcome is measured over a fixed 36-month window from issue, so recent vintages are not counted as good before they mature.
- **Schema:** the column set changed across years. Each vintage is mapped to a common schema, and the mapping is documented.
- **Not used:** Give Me Some Credit (no origination dates, so the out-of-time test would rest on a synthetic index). Home Credit Default Risk (dates are day offsets relative to each application, not calendar dates) is a possible later project.

## Primary model decision

The **WoE logistic scorecard is the primary model**, because its coefficients and bin cut-offs can be reviewed line by line, and because rule-based feature selection (IV thresholds, VIF limits) can be written down and tested.

The gradient-boosted challenger is not a replacement. It measures what the scorecard gives up in lift on the same out-of-time test. If the lift gap is small, the scorecard stands. If it is large, the gap is reported and the choice is revisited with the reviewer, not decided silently.

## What this project is for: planned steps

1. **Data loading and cleaning** (`src/`, pandas): read each vintage's file, map the schema, parse dates, apply the resolved-loan and 36-month rules, and log every row dropped and why.
2. **Leakage control** (`sql/` and `src/`): a feature snapshot date for each loan, and a rule that every feature uses only information available at origination. Missing-value handling (missing indicator plus imputation) and outlier treatment (winsorizing at fixed percentiles, fit on training data only) are documented.
3. **Exploratory analysis**: default rate by vintage and by feature, the class-imbalance ratio, and the train/test split. Class imbalance is handled with class weights or threshold choice, and the choice is reported.
4. **Binning and Information Value**: monotonic binning for numeric features, WoE encoding, and IV per feature. Features are kept or dropped by written rules, not by eye.
5. **Scorecard model**: logistic regression with statsmodels for coefficients, standard errors, and p-values. Multicollinearity is checked with variance inflation factors. A regularized (L1 or L2) variant is compared to the unregularized fit.
6. **Challenger model**: gradient-boosted trees with hyperparameters tuned by time-aware cross-validation. SHAP explains it and checks that its top drivers agree with the scorecard.
7. **Out-of-time validation**: train on earlier vintages, test on later ones. Proposed split: issue years 2008 to 2013 for training, 2014 to 2015 for the out-of-time test, and 2016 onward as a second check. Report discrimination (KS, Gini, ROC-AUC), calibration (Brier score, decile lift, observed versus predicted default rate by vintage), and stability (Population Stability Index for features and scores). Confidence intervals come from bootstrapping across loans.
8. **Decision view**: approval rate versus bad rate at candidate cut-offs. If expected loss is shown, LGD and EAD are labeled as assumptions, not estimates.
9. **Model documentation**: an SR 11-7-aligned memo covering data lineage, methodology, challenger benchmarks, known limitations, and a monitoring plan (which metrics, how often, and what triggers review).
10. **Tests**: Pytest checks for the leakage rule, the train-before-test date rule, WoE and IV against an independent calculation, and reproducibility under a fixed seed.
11. **Optional, final: survival analysis.** Kaplan-Meier curves for time-to-default and a Cox model, using the same vintage split.

## Status

| Item | Status |
|---|---|
| Dataset chosen and recorded | Partial (choice made; license check pending) |
| Data loading and cleaning | Not started |
| Leakage control | Not started |
| Exploratory analysis | Not started |
| Binning and IV | Not started |
| Scorecard model | Not started |
| Challenger model | Not started |
| Out-of-time validation | Not started |
| Decision view | Not started |
| Model documentation | Not started |
| Tests | Not started |
| Survival analysis (optional) | Not started |

An item is marked built only when its code runs and its tests pass.

## Layout (planned)

```
data/          raw and derived tables (gitignored)
sql/           one file per data-preparation step
src/           loading, binning, scorecard, challenger, validation code
notebooks/     exploratory analysis
tests/         Pytest suite
docs/          model documentation memo
```

## Limits

This project cannot show the following, and the model documentation will say so:

- **Population:** unsecured personal loans only, not card, mortgage, or auto books.
- **Rejected applicants:** the public data covers accepted loans. Rejected applications are in a separate, thinner file. Reject inference is therefore limited, and scorecard results are biased toward applicants who were already approved.
- **Data:** one dataset from one platform, over one economic period (2007 to 2018).
- **Loss parameters:** LGD and EAD are synthetic or assumed, not observed.
- **Monitoring:** no real post-deployment monitoring data. The monitoring plan is a design, not a tested process.

## Reproducing

Not yet runnable. Once code exists, the run command and the seed will be listed here.
