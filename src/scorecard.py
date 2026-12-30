"""Weight of Evidence logistic scorecard, fit on the training split only.

Kept features come from binning.py. Each loan's bin gets the training WoE value,
the training WoE values are applied to the test split without refitting, and a
logistic regression is fit on the training WoE columns. Variance inflation factors
(VIF) are computed for collinearity; a VIF above 5 is flagged.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/scorecard.py

Output:

                           Logit Regression Results
==============================================================================
Dep. Variable:            loan_status   No. Observations:               172737
Model:                          Logit   Df Residuals:                   172729
Method:                           MLE   Df Model:                            7
Date:                Tue, 29 Dec 2026   Pseudo R-squ.:                 0.04771
Time:                        19:59:15   Log-Likelihood:                -61738.
converged:                       True   LL-Null:                       -64830.
Covariance Type:            nonrobust   LLR p-value:                     0.000
==================================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
----------------------------------------------------------------------------------
const             -1.9541      0.008   -256.539      0.000      -1.969      -1.939
int_rate          -0.8075      0.018    -44.741      0.000      -0.843      -0.772
annual_inc        -0.7935      0.027    -29.374      0.000      -0.846      -0.741
dti               -0.4788      0.039    -12.275      0.000      -0.555      -0.402
inq_last_6mths    -0.7298      0.050    -14.493      0.000      -0.829      -0.631
revol_util        -0.2121      0.044     -4.798      0.000      -0.299      -0.125
home_ownership    -0.2578      0.046     -5.590      0.000      -0.348      -0.167
purpose           -0.7029      0.043    -16.472      0.000      -0.787      -0.619
==================================================================================
       feature   vif  flag
      int_rate 1.405 False
    annual_inc 1.175 False
           dti 1.105 False
inq_last_6mths 1.075 False
    revol_util 1.351 False
home_ownership 1.135 False
       purpose 1.029 False
Missing WoE values in training: 0
"""

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from binning import (
    BAD_STATUSES,
    assign_categorical_bin,
    assign_numeric_bin,
    frequent_levels,
    numeric_edges,
    woe_table,
)
from clean import add_derived_columns
from make_split import train

KEPT_NUMERIC = ["int_rate", "annual_inc", "dti", "inq_last_6mths", "revol_util"]
KEPT_CATEGORICAL = ["home_ownership", "purpose"]
VIF_LIMIT = 5.0


def fit_woe(train_d):
    bad = train_d["loan_status"].isin(BAD_STATUSES)
    fitted = {}
    for column in KEPT_NUMERIC:
        edges = numeric_edges(train_d[column])
        table = woe_table(assign_numeric_bin(train_d[column], edges), bad)
        fitted[column] = ("numeric", edges, table["woe"])
    for column in KEPT_CATEGORICAL:
        levels = frequent_levels(train_d[column])
        table = woe_table(assign_categorical_bin(train_d[column], levels), bad)
        fitted[column] = ("categorical", levels, table["woe"])
    return fitted


def apply_woe(df, fitted):
    out = pd.DataFrame(index=df.index)
    for column, (kind, spec, woe) in fitted.items():
        if kind == "numeric":
            bins = assign_numeric_bin(df[column], spec)
        else:
            bins = assign_categorical_bin(df[column], spec)
        out[column] = bins.map(woe).fillna(0.0)
    return out


def vif_table(woe_frame):
    X = sm.add_constant(woe_frame)
    rows = [
        (column, variance_inflation_factor(X.values, i))
        for i, column in enumerate(woe_frame.columns, start=1)
    ]
    return pd.DataFrame(rows, columns=["feature", "vif"])


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    y = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    model = sm.Logit(y, sm.add_constant(woe_train)).fit(disp=False)
    print(model.summary())
    vifs = vif_table(woe_train)
    vifs["flag"] = vifs["vif"] > VIF_LIMIT
    print(vifs.round(3).to_string(index=False))
    print("Missing WoE values in training:", int(woe_train.isna().sum().sum()))
