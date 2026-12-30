import math

import pandas as pd

from clean import (
    NUMERIC_COLUMNS,
    apply_cleaning,
    fit_cleaning,
    months_of_history,
    parse_credit_date,
    parse_emp_length,
)


def test_emp_length_labels():
    assert parse_emp_length("10+ years") == 10.0
    assert parse_emp_length("< 1 year") == 0.0
    assert parse_emp_length("1 year") == 1.0
    assert parse_emp_length("2 years") == 2.0


def test_emp_length_missing_stays_missing():
    assert math.isnan(parse_emp_length(float("nan")))


def test_months_of_history_from_text_dates():
    earliest = parse_credit_date(pd.Series(["Dec-1999"]))
    issue = parse_credit_date(pd.Series(["Dec-2000"]))
    assert months_of_history(earliest, issue).iloc[0] == 12


def make_frame(**overrides):
    data = {column: [1.0, 2.0, 3.0, 4.0, 5.0] for column in NUMERIC_COLUMNS}
    data.update(overrides)
    return pd.DataFrame(data)


def test_test_set_outlier_is_clipped_to_training_bound():
    params = fit_cleaning(make_frame())
    test = make_frame(dti=[100.0, 2.0, 3.0, 4.0, 5.0])
    cleaned = apply_cleaning(test, params)
    assert cleaned["dti"].iloc[0] == params["dti"]["upper"]


def test_fitting_uses_training_values_only():
    train = make_frame()
    params = fit_cleaning(train)
    apply_cleaning(make_frame(dti=[100.0, 2.0, 3.0, 4.0, 5.0]), params)
    assert params["dti"]["median"] == 3.0


def test_missing_training_value_creates_indicator_and_median_fill():
    params = fit_cleaning(make_frame(dti=[1.0, float("nan"), 3.0, 4.0, 5.0]))
    cleaned = apply_cleaning(make_frame(dti=[float("nan"), 2.0, 3.0, 4.0, 5.0]), params)
    assert cleaned["dti_missing"].iloc[0] == 1
    assert cleaned["dti"].iloc[0] == 3.5


def test_missing_value_gets_indicator_even_when_training_had_none():
    params = fit_cleaning(make_frame())
    cleaned = apply_cleaning(
        make_frame(revol_util=[float("nan"), 2.0, 3.0, 4.0, 5.0]), params
    )
    assert cleaned["revol_util_missing"].iloc[0] == 1
    assert cleaned["revol_util"].iloc[0] == params["revol_util"]["median"]
