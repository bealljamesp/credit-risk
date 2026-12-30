"""Binning and Information Value (IV) for each feature, on the training split only.

Numeric features: ten quantile bins with cut points from training, plus a
"missing" bin. Categorical features: one bin per level, with levels under 500
training loans merged into "other". Weight of Evidence (WoE) uses 0.5 smoothing.

Keep rule: 0.02 <= IV <= 0.5. Below 0.02 is dropped as weak; above 0.5 is flagged
for a leakage review. Monotonicity of bad rates is reported for numeric features only.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/binning.py

Output:

        feature        type     iv    decision monotone
        loan_amnt     numeric 0.0050 drop (weak)    False
        int_rate     numeric 0.2479        keep     True
        annual_inc     numeric 0.0901        keep     True
        emp_years     numeric 0.0126 drop (weak)    False
            dti     numeric 0.0386        keep     True
    delinq_2yrs     numeric 0.0003 drop (weak)     True
    inq_last_6mths     numeric 0.0221        keep     True
        open_acc     numeric 0.0009 drop (weak)    False
        pub_rec     numeric 0.0000 drop (weak)     True
        revol_bal     numeric 0.0112 drop (weak)    False
        revol_util     numeric 0.0381        keep    False
        total_acc     numeric 0.0114 drop (weak)    False
    history_months     numeric 0.0180 drop (weak)    False
            grade categorical 0.2269        keep     None
    home_ownership categorical 0.0296        keep     None
        purpose categorical 0.0309        keep     None
        addr_state categorical 0.0161 drop (weak)     None
"""

import numpy as np
import pandas as pd

from clean import NUMERIC_COLUMNS, add_derived_columns
from make_split import train

BAD_STATUSES = ["Charged Off", "Default"]
CATEGORICAL_COLUMNS = ["grade", "home_ownership", "purpose", "addr_state"]
MIN_LEVEL_COUNT = 500
SMOOTHING = 0.5


def numeric_edges(series, n_bins=10):
    values = series.dropna()
    edges = np.unique(
        values.quantile([i / n_bins for i in range(n_bins + 1)]).to_numpy()
    )
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def assign_numeric_bin(series, edges):
    codes = pd.cut(series, bins=edges, labels=False, include_lowest=True)
    return codes.fillna(-1).astype(int)


def frequent_levels(series, min_count=MIN_LEVEL_COUNT):
    counts = series.fillna("missing").value_counts()
    return counts[counts >= min_count].index.tolist()


def assign_categorical_bin(series, keep_levels):
    return series.fillna("missing").where(lambda s: s.isin(keep_levels), "other")


def woe_table(bins, bad):
    frame = pd.DataFrame({"bin": bins, "bad": bad})
    grouped = frame.groupby("bin")["bad"].agg(["size", "sum"])
    bad_counts = grouped["sum"]
    good_counts = grouped["size"] - bad_counts
    n_bins = len(grouped)
    dist_good = (good_counts + SMOOTHING) / (good_counts.sum() + SMOOTHING * n_bins)
    dist_bad = (bad_counts + SMOOTHING) / (bad_counts.sum() + SMOOTHING * n_bins)
    woe = np.log(dist_good / dist_bad)
    return pd.DataFrame(
        {
            "count": grouped["size"],
            "bad_rate": bad_counts / grouped["size"],
            "woe": woe,
            "iv_part": (dist_good - dist_bad) * woe,
        }
    )


def decision(iv):
    if iv < 0.02:
        return "drop (weak)"
    if iv > 0.5:
        return "review (above 0.5)"
    return "keep"


def is_monotone(table):
    rates = table.drop(-1, errors="ignore")["bad_rate"]
    return rates.is_monotonic_increasing or rates.is_monotonic_decreasing


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    bad = train_d["loan_status"].isin(BAD_STATUSES)
    rows = []
    for column in NUMERIC_COLUMNS:
        edges = numeric_edges(train_d[column])
        table = woe_table(assign_numeric_bin(train_d[column], edges), bad)
        iv = table["iv_part"].sum()
        rows.append((column, "numeric", round(iv, 4), decision(iv), is_monotone(table)))
    for column in CATEGORICAL_COLUMNS:
        levels = frequent_levels(train_d[column])
        table = woe_table(assign_categorical_bin(train_d[column], levels), bad)
        iv = table["iv_part"].sum()
        rows.append((column, "categorical", round(iv, 4), decision(iv), None))
    summary = pd.DataFrame(
        rows, columns=["feature", "type", "iv", "decision", "monotone"]
    )
    print(summary.to_string(index=False))
