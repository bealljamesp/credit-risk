"""Text-to-number parsers for the Lending Club loan columns.

These are fixed rules, not fitted values, so they carry no leakage risk.
emp_length: text labels to years ("10+ years" to 10, "< 1 year" to 0).
earliest_cr_line: text dates such as "Dec-1999" to real dates.
months_of_history: months from the earliest credit line to the issue date.

Seed and split: not applicable. No randomness and no split here.

Run command: none. This is a module, imported by tests and the feature code.

Output: not applicable.
"""

import pandas as pd


def parse_emp_length(value):
    if pd.isna(value):
        return float("nan")
    if value.startswith("<"):
        return 0.0
    if value.startswith("10+"):
        return 10.0
    return float(value.split()[0])


def parse_credit_date(series):
    return pd.to_datetime(series, format="%b-%Y")


def months_of_history(earliest, issue):
    return (issue.dt.year - earliest.dt.year) * 12 + (
        issue.dt.month - earliest.dt.month
    )


def add_derived_columns(df):
    df = df.copy()
    df["emp_years"] = df["emp_length"].apply(parse_emp_length)
    earliest = parse_credit_date(df["earliest_cr_line"])
    df["history_months"] = months_of_history(earliest, df["issue_d"])
    return df


NUMERIC_COLUMNS = [
    "loan_amnt",
    "int_rate",
    "annual_inc",
    "emp_years",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "history_months",
]


def fit_cleaning(train):
    params = {}
    for column in NUMERIC_COLUMNS:
        params[column] = {
            "median": train[column].median(),
            "lower": train[column].quantile(0.01),
            "upper": train[column].quantile(0.99),
            "has_missing": bool(train[column].isna().any()),
        }
    return params


def apply_cleaning(df, params):
    df = df.copy()
    for column in NUMERIC_COLUMNS:
        p = params[column]
        df[f"{column}_missing"] = df[column].isna().astype(int)
        df[column] = df[column].fillna(p["median"]).clip(p["lower"], p["upper"])
    return df
