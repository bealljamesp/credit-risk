"""Gradient-boosted challenger on the scorecard's seven features, with the same out-of-time test.

Uses the five kept numeric features on their raw values, where missing values are handled
natively by the trees, and the two kept categorical features as integer codes from the
scorecard's bins (training levels, with unseen levels mapped to "other").
Early stopping is off, so max_iter is the number of trees. Hyperparameters are chosen by
year-based cross-validation on training only: train on 2008-2010 and validate on 2011, train on
2008-2011 and validate on 2012, train on 2008-2012 and validate on 2013. The chosen model is
refit on all training years and scored on the 2014-2015 test loans. Reports AUC and KS
against the scorecard, and the mean absolute SHAP value of each feature on 5,000 test loans.

Seed and split: random_state 42 for the model and for the SHAP sample. The split is by issue
date (see make_split.py).

Run command: python src/challenger.py

Output:

0.6586  {'learning_rate': 0.05, 'max_depth': 3, 'max_iter': 100}
0.6571  {'learning_rate': 0.05, 'max_depth': 3, 'max_iter': 300}
0.6565  {'learning_rate': 0.05, 'max_depth': 5, 'max_iter': 100}
0.6469  {'learning_rate': 0.05, 'max_depth': 5, 'max_iter': 300}
0.6584  {'learning_rate': 0.1, 'max_depth': 3, 'max_iter': 100}
0.6508  {'learning_rate': 0.1, 'max_depth': 3, 'max_iter': 300}
0.6526  {'learning_rate': 0.1, 'max_depth': 5, 'max_iter': 100}
0.6352  {'learning_rate': 0.1, 'max_depth': 5, 'max_iter': 300}
chosen: {'learning_rate': 0.05, 'max_depth': 3, 'max_iter': 100}
challenger test AUC 0.6703
challenger test KS 0.2475
scorecard test AUC 0.6676, KS 0.2431 (from validate.py)
mean |SHAP| on 5,000 test loans:
dti               0.5067
inq_last_6mths    0.3963
revol_util        0.1112
home_ownership    0.0751
int_rate          0.0212
purpose           0.0204
annual_inc        0.0192
"""

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve

from binning import BAD_STATUSES, assign_categorical_bin, frequent_levels
from scorecard import KEPT_CATEGORICAL, KEPT_NUMERIC

SEED = 42


def fit_levels(train_d):
    return {column: frequent_levels(train_d[column]) for column in KEPT_CATEGORICAL}


def encode(df, levels_by_column):
    frame = pd.DataFrame(index=df.index)
    for column in KEPT_NUMERIC:
        frame[column] = df[column]
    for column in KEPT_CATEGORICAL:
        levels = levels_by_column[column]
        cats = sorted(set(levels) | {"other"})
        codes = {level: i for i, level in enumerate(cats)}
        frame[column] = assign_categorical_bin(df[column], levels).map(codes)
    return frame


def categorical_indices(frame):
    return [list(frame.columns).index(column) for column in KEPT_CATEGORICAL]


def year_folds(train_d):
    years = train_d["issue_d"].dt.year
    return [
        (years <= 2010, years == 2011),
        (years <= 2011, years == 2012),
        (years <= 2012, years == 2013),
    ]


GRID = [
    {"learning_rate": lr, "max_depth": depth, "max_iter": iters}
    for lr in [0.05, 0.1]
    for depth in [3, 5]
    for iters in [100, 300]
]


def cv_auc(train_d, params):
    y = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    scores = []
    for fit_mask, val_mask in year_folds(train_d):
        fit_d, val_d = train_d[fit_mask], train_d[val_mask]
        levels = fit_levels(fit_d)
        X_fit, X_val = encode(fit_d, levels), encode(val_d, levels)
        model = HistGradientBoostingClassifier(
            random_state=SEED,
            categorical_features=categorical_indices(X_fit),
            **params,
            early_stopping=False,
        )
        model.fit(X_fit, y[fit_mask])
        scores.append(roc_auc_score(y[val_mask], model.predict_proba(X_val)[:, 1]))
    return float(np.mean(scores))


def choose_params(train_d):
    results = [(cv_auc(train_d, params), params) for params in GRID]
    best_auc, best = max(results, key=lambda result: result[0])
    return best, results


def fit_final(train_d, params):
    y = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    levels = fit_levels(train_d)
    X = encode(train_d, levels)
    model = HistGradientBoostingClassifier(
        random_state=SEED,
        categorical_features=categorical_indices(X),
        **params,
        early_stopping=False,
    )
    model.fit(X, y)
    return model, levels


if __name__ == "__main__":
    from make_split import test, train

    best, results = choose_params(train)
    for auc, params in results:
        print(f"{auc:.4f}  {params}")
    print("chosen:", best)

    model, levels = fit_final(train, best)
    y_test = test["loan_status"].isin(BAD_STATUSES).astype(int)
    X_test = encode(test, levels)
    score = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, score)
    print(f"challenger test AUC {roc_auc_score(y_test, score):.4f}")
    print(f"challenger test KS {np.max(tpr - fpr):.4f}")
    print("scorecard test AUC 0.6676, KS 0.2431 (from validate.py)")

    sample = X_test.sample(n=5000, random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):
        values = values[1]
    importance = pd.Series(
        np.abs(values).mean(axis=0), index=sample.columns
    ).sort_values(ascending=False)
    print("mean |SHAP| on 5,000 test loans:")
    print(importance.round(4).to_string())
