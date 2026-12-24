# [IN PROGRESS]

# credit-risk

**Probability of Default (PD) scorecard and out-of-time validation.** Status: planning. No code is in this repo yet.

Synthetic or public data only. This project is not built on any employer's data or material.

## What this project is for

To show, with SQL and Python, that I can build and validate a consumer credit PD model the way a risk analyst would:

1. Prepare loan-level data without leaking future information into features.
2. Build an interpretable scorecard (Weight of Evidence logistic regression) and a gradient-boosted challenger.
3. Test both out of time, across loan vintages, not only on a random holdout.
4. Judge discrimination, calibration, and stability, and state what the model cannot support.
5. Document the model the way model-governance teams expect (SR 11-7 style).

## Dataset (decision pending)

The model needs a **dated** dataset, because out-of-time validation splits by origination date. Candidates:

- **Give Me Some Credit** (Kaggle): well known, but it has no origination dates. Out-of-time testing would need a synthetic time index, which must be labeled as such.
- **Home Credit Default Risk** (Kaggle): larger, multiple related tables, relative day offsets. Good practice for joins and leakage control.
- **Lending Club accepted loans** (public release): has issue dates and a realistic default label, but the schema changed over time and needs cleaning.

The chosen dataset, its license, and its citation go here once decided.

## Planned steps

1. **Data preparation and leakage control** (`sql/` and `src/`): joins across tables, a feature snapshot date for each loan, and a rule that every feature uses only information available at origination. Document missing-value handling (missing indicator plus imputation) and outlier treatment (winsorizing at fixed percentiles, fit on training data only).
2. **Exploratory analysis**: default rate by vintage and by feature, the class-imbalance ratio, and the stratified train/test split. Class imbalance is handled with class weights or threshold choice, and the choice is reported.
3. **Binning and Information Value**: monotonic binning for numeric features, WoE encoding, and IV per feature. Features are kept or dropped by written rules, not by eye.
4. **Scorecard model**: logistic regression with statsmodels for coefficients, standard errors, and p-values. Multicollinearity is checked with variance inflation factors. A regularized (L1 or L2) variant is compared to the unregularized fit.
5. **Challenger model**: gradient-boosted trees with hyperparameters tuned by time-aware cross-validation. SHAP is used to explain it and to check that its top drivers agree with the scorecard.
6. **Out-of-time validation**: train on earlier vintages, test on later ones. Report discrimination (KS, Gini, ROC-AUC), calibration (Brier score, decile lift, observed versus predicted default rate by vintage), and stability (Population Stability Index for features and for scores). Confidence intervals come from bootstrapping across loans.
7. **Decision view**: approval rate versus bad rate at candidate cut-offs. If expected loss is shown, LGD and EAD are labeled as assumptions, not estimates.
8. **Model documentation**: an SR 11-7-aligned memo covering data lineage, methodology, challenger benchmarks, known limitations, and a monitoring plan (which metrics, how often, and what triggers review).
9. **Tests**: Pytest checks for the leakage rule, WoE and IV calculations against an independent calculation, and reproducibility under a fixed seed.

## Layout (planned)

```
data/          raw and derived tables (gitignored)
sql/           one file per data-preparation step
src/           binning, scorecard, challenger, validation code
notebooks/     exploratory analysis
tests/         Pytest suite
docs/          model documentation memo
```

## Reproducing

Not yet runnable. Once code exists, the run command and the seed will be listed here.


Suggested additions:

Dataset (most important). Give Me Some Credit has no origination dates, so the out-of-time test would rest on a synthetic index. Lending Club has real issue dates and is the better fit for the vintage test. Pick it before step 1 and check its license.
Scorecard-versus-boosting trade-off. The README says the scorecard is interpretable but never states the choice as a decision. Add one line: why the scorecard is the primary model, and what the challenger costs or gains in lift. Your companion checklist requires this.
Pandas wrangling. Step 1 covers joins and leakage but not cleaning messy raw data. Name pandas and add a cleaning step.
Reject inference (optional). The scorecard only sees approved loans, so its results are biased toward the applicants who were already approved. One paragraph in the limits section is enough.
Survival analysis (optional, later). If you add it, make it a final optional step: Kaplan-Meier curves for time-to-default and a Cox model, using the same vintage split.
Limits section. End the README with what the project cannot show: synthetic LGD and EAD, a single dataset, no real monitoring data.