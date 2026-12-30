"""Load the Lending Club accepted-loans file and print a summary.

Reads data/raw/loan.csv
Keeps the columns the project needs.
Parses issue_d as a date.
Keeps 36-month loans with resolved statuses.
Keeps loans issued on or before the issue-date cutoff.
Prints row counts, the issue-date range, and loan_status counts.
Does not modify or save any data.

Seed and split: no randomness, so no seed. No train/test split happens here.

Run command: python src/load_loans.py

Output:

    Total rows: 2260668
    Issue date range: 2007-06-01 00:00:00 to 2018-12-01 00:00:00
    Loan status counts:
    loan_status
    Fully Paid                                             1041952
    Current                                                 919695
    Charged Off                                             261655
    Late (31-120 days)                                       21897
    In Grace Period                                           8952
    Late (16-30 days)                                         3737
    Does not meet the credit policy. Status:Fully Paid        1988
    Does not meet the credit policy. Status:Charged Off        761
    Default                                                     31
    Name: count, dtype: int64
"""

import pandas as pd

ISSUE_COLUMNS = [
    "id",
    "loan_amnt",
    "term",
    "int_rate",
    "grade",
    "annual_inc",
    "emp_length",
    "home_ownership",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "issue_d",
    "loan_status",
]

DATA_PATH = "data/raw/loan.csv"
ISSUE_CUTOFF = pd.Timestamp("2015-12-31")  # max last_pymnt_d 2019-02-01
RESOLVED_STATUSES = ["Fully Paid", "Charged Off", "Default"]


loans = pd.read_csv(DATA_PATH, usecols=ISSUE_COLUMNS, low_memory=False)

loans["issue_d"] = pd.to_datetime(loans["issue_d"], format="%b-%Y")
loans["term"] = loans["term"].str.strip()


loans = loans[
    (loans["term"] == "36 months")
    & (loans["loan_status"].isin(RESOLVED_STATUSES))
    & (loans["issue_d"] <= ISSUE_CUTOFF)
]

if __name__ == "__main__":
    print(f"Total rows: {len(loans)}")
    print(f"Issue date range: {loans['issue_d'].min()} to {loans['issue_d'].max()}")
    print("Loan status counts:")
    print(loans["loan_status"].value_counts())
