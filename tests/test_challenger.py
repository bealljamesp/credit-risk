import numpy as np
import pandas as pd

from challenger import categorical_indices, encode, fit_levels, year_folds
from scorecard import KEPT_CATEGORICAL, KEPT_NUMERIC


def make_frame(n=1200):
    rng = np.random.default_rng(0)
    even = np.arange(n) % 2 == 0
    return pd.DataFrame(
        {
            "int_rate": rng.uniform(5, 25, n),
            "annual_inc": rng.uniform(20000, 150000, n),
            "dti": rng.uniform(0, 40, n),
            "inq_last_6mths": rng.integers(0, 5, n).astype(float),
            "revol_util": rng.uniform(0, 100, n),
            "home_ownership": np.where(even, "RENT", "OWN"),
            "purpose": np.where(even, "car", "debt_consolidation"),
        }
    )


def test_numeric_columns_keep_raw_values_and_missing():
    frame = make_frame()
    frame.loc[0, "dti"] = np.nan
    encoded = encode(frame, fit_levels(frame))
    assert list(encoded.columns) == KEPT_NUMERIC + KEPT_CATEGORICAL
    assert np.isnan(encoded.loc[0, "dti"])
    assert encoded.loc[1, "int_rate"] == frame.loc[1, "int_rate"]


def test_categorical_codes_are_integers_with_no_missing():
    frame = make_frame()
    encoded = encode(frame, fit_levels(frame))
    for column in KEPT_CATEGORICAL:
        assert pd.api.types.is_integer_dtype(encoded[column])
        assert encoded[column].notna().all()


def test_unseen_level_gets_other_code():
    frame = make_frame()
    levels = fit_levels(frame)
    new = make_frame(n=10)
    new.loc[0, "purpose"] = "wedding"
    encoded = encode(new, levels)
    cats = sorted(set(levels["purpose"]) | {"other"})
    assert encoded.loc[0, "purpose"] == cats.index("other")


def test_categorical_indices_point_at_categorical_columns():
    frame = make_frame()
    encoded = encode(frame, fit_levels(frame))
    indices = categorical_indices(encoded)
    assert [encoded.columns[i] for i in indices] == KEPT_CATEGORICAL


def test_year_folds_fit_on_earlier_years_only():
    frame = make_frame(n=600)
    years = np.repeat(np.arange(2008, 2014), 100)
    frame["issue_d"] = pd.to_datetime([f"{y}-06-01" for y in years])
    folds = year_folds(frame)
    assert len(folds) == 3
    for fit_mask, val_mask in folds:
        fit_years = frame.loc[fit_mask, "issue_d"].dt.year
        val_years = frame.loc[val_mask, "issue_d"].dt.year
        assert fit_years.max() < val_years.min()
        assert val_years.nunique() == 1
