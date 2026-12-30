"""Split the resolved 36-month loans into an out-of-time train and test set.

Reads the filtered table from load_resolved_loans() in src/load_loans.py.
Training: loans issued 2008-01-01 to 2013-12-31.
Out-of-time test: loans issued 2014-01-01 to 2015-12-31.
Loans issued in 2007 are dropped because their volume is small.
Prints the row count and Charged Off rate for each split.
Does not modify or save any data.

Seed and split: no randomness, so no seed. The split is by issue date, not random.

Run command: python src/make_split.py

Output:

train: rows 172737, bad rate 0.1243
test: rows 445423, bad rate 0.1445
"""

from load_loans import load_resolved_loans

loans = load_resolved_loans()

train = loans[loans["issue_d"].dt.year.between(2008, 2013)]
test = loans[loans["issue_d"].dt.year.between(2014, 2015)]

if __name__ == "__main__":
    for name, part in [("train", train), ("test", test)]:
        bad = part["loan_status"].isin(["Charged Off", "Default"])
        print(f"{name}: rows {len(part)}, bad rate {bad.mean():.4f}")
