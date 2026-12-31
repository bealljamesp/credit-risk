import numpy as np
import pytest
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve

from binning import BAD_STATUSES
from challenger import encode, fit_final
from clean import add_derived_columns
from load_loans import load_resolved_loans
from make_split import test, train
from scorecard import apply_woe, fit_woe

CHALLENGER_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 100}
TOL = 5e-5


@pytest.fixture(scope="module")
def scored():
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    woe_test = apply_woe(test_d, fitted)
    y_train = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    y_test = test_d["loan_status"].isin(BAD_STATUSES).astype(int).to_numpy()
    model = sm.Logit(y_train, sm.add_constant(woe_train)).fit(disp=False)
    score = model.predict(sm.add_constant(woe_test)).to_numpy()
    return y_test, score


def test_resolved_sample_size():
    assert len(load_resolved_loans()) == 618411


def test_split_sizes_and_bad_rates():
    assert len(train) == 172737
    assert len(test) == 445423
    assert train["loan_status"].isin(BAD_STATUSES).mean() == pytest.approx(
        0.1243, abs=TOL
    )
    assert test["loan_status"].isin(BAD_STATUSES).mean() == pytest.approx(
        0.1445, abs=TOL
    )


def test_scorecard_auc_and_ks_match_recorded(scored):
    y_test, score = scored
    fpr, tpr, _ = roc_curve(y_test, score)
    assert roc_auc_score(y_test, score) == pytest.approx(0.6676, abs=TOL)
    assert (tpr - fpr).max() == pytest.approx(0.2431, abs=TOL)


def test_challenger_fit_is_deterministic_and_matches_recorded_auc():
    model_a, levels = fit_final(train, CHALLENGER_PARAMS)
    model_b, _ = fit_final(train, CHALLENGER_PARAMS)
    X_test = encode(test, levels)
    pred_a = model_a.predict_proba(X_test)[:, 1]
    pred_b = model_b.predict_proba(X_test)[:, 1]
    assert np.array_equal(pred_a, pred_b)
    y_test = test["loan_status"].isin(BAD_STATUSES).astype(int).to_numpy()
    assert roc_auc_score(y_test, pred_a) == pytest.approx(0.6703, abs=TOL)
