"""Build the cleaned train and test tables and report what the cleaning did.

Reads the split from make_split.py, which reads the filtered loans from
src/load_loans.py. Adds derived columns, fits the cleaning on training data only,
and applies the fitted values to both splits. Nothing is saved to disk.

Reports per split: row count, column count, the missing-value indicators created,
and how many values fall outside the training bounds before clipping.

Seed and split: no randomness. The split is by issue date (see make_split.py).

Run command: python src/build_dataset.py

Output:

    train: rows 172737, columns 36
    indicators: ['loan_amnt_missing', 'int_rate_missing', 'annual_inc_missing', 'emp_years_missing', 'dti_missing', 'delinq_2yrs_missing', 'inq_last_6mths_missing', 'open_acc_missing', 'pub_rec_missing', 'revol_bal_missing', 'revol_util_missing', 'total_acc_missing', 'history_months_missing']
    loan_amnt: 1646 values outside training bounds
    int_rate: 2989 values outside training bounds
    annual_inc: 3449 values outside training bounds
    dti: 3450 values outside training bounds
    delinq_2yrs: 1185 values outside training bounds
    inq_last_6mths: 915 values outside training bounds
    open_acc: 2425 values outside training bounds
    pub_rec: 1287 values outside training bounds
    revol_bal: 3452 values outside training bounds
    revol_util: 3341 values outside training bounds
    total_acc: 2750 values outside training bounds
    history_months: 3279 values outside training bounds
    test: rows 445423, columns 36
    indicators: ['loan_amnt_missing', 'int_rate_missing', 'annual_inc_missing', 'emp_years_missing', 'dti_missing', 'delinq_2yrs_missing', 'inq_last_6mths_missing', 'open_acc_missing', 'pub_rec_missing', 'revol_bal_missing', 'revol_util_missing', 'total_acc_missing', 'history_months_missing']
    loan_amnt: 3230 values outside training bounds
    int_rate: 16786 values outside training bounds
    annual_inc: 11131 values outside training bounds
    dti: 22075 values outside training bounds
    delinq_2yrs: 7113 values outside training bounds
    inq_last_6mths: 2211 values outside training bounds
    open_acc: 13278 values outside training bounds
    pub_rec: 15311 values outside training bounds
    revol_bal: 8785 values outside training bounds
    revol_util: 8993 values outside training bounds
    total_acc: 8951 values outside training bounds
    history_months: 12557 values outside training bounds
"""

from clean import NUMERIC_COLUMNS, add_derived_columns, apply_cleaning, fit_cleaning
from make_split import test, train


def describe(name, raw, cleaned, params):
    print(f"{name}: rows {len(cleaned)}, columns {cleaned.shape[1]}")
    indicators = [column for column in cleaned.columns if column.endswith("_missing")]
    print(f"  indicators: {indicators}")
    for column in NUMERIC_COLUMNS:
        p = params[column]
        outside = ((raw[column] < p["lower"]) | (raw[column] > p["upper"])).sum()
        if outside:
            print(f"  {column}: {outside} values outside training bounds")


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    params = fit_cleaning(train_d)
    describe("train", train_d, apply_cleaning(train_d, params), params)
    describe("test", test_d, apply_cleaning(test_d, params), params)
