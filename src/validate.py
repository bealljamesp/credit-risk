"""Out-of-time validation of the WoE scorecard on the 2014-2015 test loans.

Fits on the 2008-2013 training loans only, then scores the test loans with the training
WoE values. Reports:
- missing WoE values in the test split, and the rows dropped for them;
- discrimination for the scorecard and for a one-feature benchmark on int_rate:
  AUC, Gini (2 x AUC - 1), and KS (maximum gap between the true-positive and false-positive rates);
- the training AUC, to show how much discrimination drops out of time;
- calibration by issue year: predicted against observed bad rate.

Bad means Charged Off or Default.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/validate.py

Output:

Test rows dropped for missing WoE: 0
Training AUC: 0.6614
Test scorecard: AUC 0.6676, Gini 0.3352, KS 0.2431
Test benchmark (int_rate): AUC 0.6654, Gini 0.3309, KS 0.2451
Calibration by issue year (test):
      observed  predicted   loans
year
2014    0.1373     0.1205  162570
2015    0.1487     0.1075  282853
"""

import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve

from binning import BAD_STATUSES
from clean import add_derived_columns
from make_split import test, train
from scorecard import apply_woe, fit_woe


def discrimination(y, score):
    auc = roc_auc_score(y, score)
    fpr, tpr, _ = roc_curve(y, score)
    return auc, 2 * auc - 1, (tpr - fpr).max()


def calibration_by_year(issue_year, y, score):
    frame = pd.DataFrame({"year": issue_year, "y": y, "score": score})
    return frame.groupby("year").agg(
        observed=("y", "mean"), predicted=("score", "mean"), loans=("y", "size")
    )


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    woe_test = apply_woe(test_d, fitted)
    y_train = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    y_test = test_d["loan_status"].isin(BAD_STATUSES).astype(int)

    model = sm.Logit(y_train, sm.add_constant(woe_train)).fit(disp=False)
    bench = sm.Logit(y_train, sm.add_constant(woe_train[["int_rate"]])).fit(disp=False)

    complete = woe_test.notna().all(axis=1)
    print(f"Test rows dropped for missing WoE: {int((~complete).sum())}")
    y_t = y_test[complete]
    score = model.predict(sm.add_constant(woe_test[complete]))
    bench_score = bench.predict(sm.add_constant(woe_test.loc[complete, ["int_rate"]]))

    train_auc = roc_auc_score(y_train, model.predict(sm.add_constant(woe_train)))
    print(f"Training AUC: {train_auc:.4f}")
    for name, s in [("scorecard", score), ("benchmark (int_rate)", bench_score)]:
        auc, gini, ks = discrimination(y_t, s)
        print(f"Test {name}: AUC {auc:.4f}, Gini {gini:.4f}, KS {ks:.4f}")

    print("Calibration by issue year (test):")
    print(
        calibration_by_year(test_d.loc[complete, "issue_d"].dt.year, y_t, score).round(
            4
        )
    )
