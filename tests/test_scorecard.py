import pandas as pd

from scorecard import apply_woe, fit_woe


def make_frame(n=1000):
    index = range(n)
    return pd.DataFrame(
        {
            "int_rate": [float(i) for i in index],
            "annual_inc": [float(i) for i in index],
            "dti": [float(i) for i in index],
            "inq_last_6mths": [float(i % 5) for i in index],
            "revol_util": [float(i) for i in index],
            "home_ownership": ["RENT" if i % 2 == 0 else "OWN" for i in index],
            "purpose": ["car" if i % 2 == 0 else "debt" for i in index],
            "loan_status": [
                "Charged Off" if i % 4 == 0 else "Fully Paid" for i in index
            ],
        }
    )


def test_training_rows_get_training_woe():
    frame = make_frame()
    fitted = fit_woe(frame)
    woe = apply_woe(frame, fitted)
    car_rows = frame["purpose"] == "car"
    assert (woe.loc[car_rows, "purpose"] == fitted["purpose"][2].loc["car"]).all()


def test_test_rows_use_training_woe_without_refit():
    fitted = fit_woe(make_frame())
    test = make_frame().iloc[:10].copy()
    test["purpose"] = "car"
    woe = apply_woe(test, fitted)
    assert (woe["purpose"] == fitted["purpose"][2].loc["car"]).all()


def test_unseen_level_gets_neutral_woe():
    fitted = fit_woe(make_frame())
    test = make_frame().iloc[:2].copy()
    test["purpose"] = "boat"
    woe = apply_woe(test, fitted)
    assert (woe["purpose"] == 0.0).all()


def test_out_of_range_numeric_gets_top_bin_woe():
    fitted = fit_woe(make_frame())
    test = make_frame().iloc[:2].copy()
    test["int_rate"] = 1e6
    woe = apply_woe(test, fitted)
    _, _, int_woe = fitted["int_rate"]
    assert woe["int_rate"].iloc[0] == int_woe.loc[int_woe.index.max()]


def test_missing_numeric_value_gets_neutral_woe_when_training_had_none():
    fitted = fit_woe(make_frame())
    test = make_frame().iloc[:2].copy()
    test["int_rate"] = float("nan")
    woe = apply_woe(test, fitted)
    assert (woe["int_rate"] == 0.0).all()
