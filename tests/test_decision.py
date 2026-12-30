import numpy as np

from decision import approve_lowest_risk, decision_row


def test_approve_lowest_risk_takes_the_lowest_scores():
    score = np.array([0.30, 0.10, 0.20, 0.40, 0.05])
    approved, cutoff = approve_lowest_risk(score, 0.4)
    assert np.array_equal(approved, np.array([False, True, False, False, True]))
    assert cutoff == 0.10


def test_full_approval_approves_every_loan():
    score = np.array([0.30, 0.10, 0.20, 0.40, 0.05])
    approved, cutoff = approve_lowest_risk(score, 1.0)
    assert approved.all()
    assert cutoff == 0.40


def test_decision_row_with_same_benchmark_matches_scorecard():
    y = np.array([1, 0, 0, 1, 0])
    score = np.array([0.30, 0.10, 0.20, 0.40, 0.05])
    row = decision_row(y, score, score, 0.6)
    assert row["bad rate approved"] == 0.0
    assert row["bads declined"] == 1.0
    assert row["benchmark bad rate approved"] == 0.0
    assert row["benchmark bads declined"] == 1.0


def test_decision_row_separates_scorecard_from_benchmark():
    y = np.array([1, 0, 0, 1, 0])
    score = np.array([0.30, 0.10, 0.20, 0.40, 0.05])
    bench = np.array([0.50, 0.40, 0.30, 0.01, 0.20])
    row = decision_row(y, score, bench, 0.4)
    assert row["PD cut-off"] == 0.10
    assert row["bad rate approved"] == 0.0
    assert row["bads declined"] == 1.0
    assert row["benchmark bad rate approved"] == 0.5
    assert row["benchmark bads declined"] == 0.5
