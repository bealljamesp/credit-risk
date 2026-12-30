"""Exploratory checks on the loan data: vintage pattern, missingness, and class balance.

Uses the split from make_split.py and the derived columns from clean.py. Reports
the default rate by issue year across train and test; the bad rate with and without
a missing value for each numeric feature, on the training split only; and the
overall bad rate for each split. Bad means Charged Off or Default.

Nothing is fitted and nothing is saved. Feature relationships are checked on the
training split only, so test-period results don't shape the choices.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/explore.py

Output:

    Default rate by issue year (train and test):
            size    mean
    issue_d
    2008       1562  0.1581
    2009       4716  0.1260
    2010       8466  0.0995
    2011      14101  0.1063
    2012      43470  0.1358
    2013     100422  0.1233
    2014     162570  0.1373
    2015     282853  0.1487
    Bad rate with and without a missing value (training split):
        feature  missing_rows  bad_if_missing  bad_if_present
    0   emp_years          7533          0.1816          0.1216
    1  revol_util           144          0.1736          0.1242
    Overall bad rate:
    train: 0.1243
    test:  0.1445
"""

import pandas as pd

from clean import NUMERIC_COLUMNS, add_derived_columns
from make_split import test, train

BAD_STATUSES = ["Charged Off", "Default"]


def default_by_year(table):
    bad = table["loan_status"].isin(BAD_STATUSES)
    return bad.groupby(table["issue_d"].dt.year).agg(["size", "mean"])


def bad_rate_by_missingness(table):
    bad = table["loan_status"].isin(BAD_STATUSES)
    rows = []
    for column in NUMERIC_COLUMNS:
        missing = table[column].isna()
        if missing.any():
            rows.append(
                (column, missing.sum(), bad[missing].mean(), bad[~missing].mean())
            )
    return pd.DataFrame(
        rows, columns=["feature", "missing_rows", "bad_if_missing", "bad_if_present"]
    )


if __name__ == "__main__":
    print("Default rate by issue year (train and test):")
    print(default_by_year(pd.concat([train, test])).round(4))

    train_d = add_derived_columns(train)
    print("Bad rate with and without a missing value (training split):")
    print(bad_rate_by_missingness(train_d).round(4))

    print("Overall bad rate:")
    print(f"  train: {train['loan_status'].isin(BAD_STATUSES).mean():.4f}")
    print(f"  test:  {test['loan_status'].isin(BAD_STATUSES).mean():.4f}")
