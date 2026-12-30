import math

import pandas as pd
import pytest

from binning import (
    assign_categorical_bin,
    assign_numeric_bin,
    decision,
    frequent_levels,
    numeric_edges,
    woe_table,
)


def test_woe_table_matches_hand_computed_iv():
    bins = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])
    bad = pd.Series([True, False, False, False, True, True, True, False])
    table = woe_table(bins, bad)
    assert table["bad_rate"].tolist() == [0.25, 0.75]
    assert table["iv_part"].sum() == pytest.approx(0.8 * math.log(7 / 3))


def test_numeric_edges_and_missing_bin():
    series = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    edges = numeric_edges(series, n_bins=2)
    bins = assign_numeric_bin(pd.Series([0.0, 9.0, float("nan")]), edges)
    assert bins.tolist() == [0, 1, -1]


def test_frequent_levels_and_other_bucket():
    series = pd.Series(["a", "a", "a", "b", None])
    levels = frequent_levels(series, min_count=2)
    assert levels == ["a"]
    assert assign_categorical_bin(series, levels).tolist() == [
        "a",
        "a",
        "a",
        "other",
        "other",
    ]


def test_keep_rule_thresholds():
    assert decision(0.01) == "drop (weak)"
    assert decision(0.3) == "keep"
    assert decision(0.6) == "review (above 0.5)"
