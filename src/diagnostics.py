"""Brier score, decile lift, and Population Stability Index (PSI) for the WoE scorecard.

Fits on 2008-2013 training loans and scores the 2014-2015 test loans, as in validate.py.
Reports:
- Brier score for the scorecard, against a constant prediction at the training bad rate;
- decile lift on the test loans: bad rate in each score decile divided by the overall rate,
  highest-risk decile first;
- PSI of the score and of each kept feature, comparing test bin shares with training bin shares.
  PSI below 0.10 is stable, 0.10 to 0.25 is a moderate shift, above 0.25 is a major shift.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/diagnostics.py

Output:

Brier score: scorecard 0.1196, constant 0.1240
Decile table (test, highest risk first):
        loans  bad_rate    lift
decile
9       44543    0.2818  1.9502
8       44542    0.2274  1.5737
7       44542    0.1981  1.3711
6       44516    0.1680  1.1625
5       44568    0.1453  1.0057
4       44528    0.1261  0.8730
3       44554    0.1087  0.7519
2       44533    0.0886  0.6129
1       44554    0.0633  0.4383
0       44543    0.0377  0.2607
PSI, test against training:
  score: 0.0445
  int_rate: 0.1046
  annual_inc: 0.0083
  dti: 0.0634
  inq_last_6mths: 0.0225
  revol_util: 0.0304
  home_ownership: 0.0119
  purpose: 0.0852
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import brier_score_loss

from binning import (
    BAD_STATUSES,
    assign_categorical_bin,
    assign_numeric_bin,
    numeric_edges,
)
from clean import add_derived_columns
from make_split import test, train
from scorecard import KEPT_CATEGORICAL, KEPT_NUMERIC, apply_woe, fit_woe

PSI_EPS = 1e-6


def decile_table(y, score):
    frame = pd.DataFrame({"y": y, "score": score})
    frame["decile"] = pd.qcut(frame["score"], 10, labels=False, duplicates="drop")
    table = frame.groupby("decile").agg(loans=("y", "size"), bad_rate=("y", "mean"))
    table["lift"] = table["bad_rate"] / frame["y"].mean()
    return table.sort_index(ascending=False)


def psi(expected_bins, actual_bins):
    expected = expected_bins.value_counts(normalize=True)
    actual = actual_bins.value_counts(normalize=True)
    index = expected.index.union(actual.index)
    e = expected.reindex(index, fill_value=0) + PSI_EPS
    a = actual.reindex(index, fill_value=0) + PSI_EPS
    return float(((a - e) * np.log(a / e)).sum())


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    woe_test = apply_woe(test_d, fitted)
    y_train = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    y_test = test_d["loan_status"].isin(BAD_STATUSES).astype(int)

    model = sm.Logit(y_train, sm.add_constant(woe_train)).fit(disp=False)
    complete = woe_test.notna().all(axis=1)
    score_train = model.predict(sm.add_constant(woe_train))
    score_test = model.predict(sm.add_constant(woe_test[complete]))
    y_t = y_test[complete]

    constant = np.full(len(y_t), y_train.mean())
    print(
        f"Brier score: scorecard {brier_score_loss(y_t, score_test):.4f}, "
        f"constant {brier_score_loss(y_t, constant):.4f}"
    )

    print("Decile table (test, highest risk first):")
    print(decile_table(y_t, score_test).round(4).to_string())

    print("PSI, test against training:")
    edges = numeric_edges(score_train)
    score_psi = psi(
        assign_numeric_bin(score_train, edges), assign_numeric_bin(score_test, edges)
    )
    print(f"  score: {score_psi:.4f}")
    for column in KEPT_NUMERIC + KEPT_CATEGORICAL:
        kind, spec, _ = fitted[column]
        assign = assign_numeric_bin if kind == "numeric" else assign_categorical_bin
        value = psi(
            assign(train_d[column], spec), assign(test_d.loc[complete, column], spec)
        )
        print(f"  {column}: {value:.4f}")
