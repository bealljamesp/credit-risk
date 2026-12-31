import numpy as np
import pandas as pd
import pytest

from survival import cumulative_default, survival_frame


def make_loans(rows):
    return pd.DataFrame(
        {
            "issue_d": pd.to_datetime([r[0] for r in rows]),
            "last_pymnt_d": [r[1] for r in rows],
            "loan_status": [r[2] for r in rows],
        }
    )


def test_survival_frame_codes_durations_and_events():
    loans = make_loans(
        [
            ("2010-01-01", "Jul-2010", "Charged Off"),
            ("2010-01-01", "Jan-2013", "Fully Paid"),
            ("2010-01-01", "Jul-2011", "Fully Paid"),
            ("2010-01-01", "Jan-2014", "Charged Off"),
        ]
    )
    frame = survival_frame(loans)
    assert list(frame["duration"]) == [6, 36, 18, 36]
    assert list(frame["event"]) == [1, 0, 2, 1]


def test_missing_payment_date_gets_floor_duration_and_counts_as_default():
    loans = make_loans([("2010-01-01", None, "Charged Off")])
    frame = survival_frame(loans)
    assert frame["duration"].iloc[0] == 1
    assert frame["event"].iloc[0] == 1


def test_cumulative_default_matches_hand_calculation():
    durations = np.array([1, 2, 3, 4])
    events = np.array([1, 2, 0, 1])
    values = cumulative_default(durations, events, [1, 3, 4])
    assert values == pytest.approx([0.25, 0.25, 0.75])


def test_cumulative_default_is_zero_when_no_defaults():
    durations = np.array([5, 10])
    events = np.array([2, 0])
    (value,) = cumulative_default(durations, events, [10])
    assert value == pytest.approx(0.0)
