"""Bootstrap confidence intervals for the scorecard, the int_rate benchmark, and the challenger.

Fits on 2008-2013 training loans and scores the 2014-2015 test loans, as in validate.py.
The challenger is the gradient-boosted model from challenger.py with the settings it chose.
Resamples the test loans with replacement 1,000 times. Each resample uses the same loans
for every model, so the gaps reflect the models, not the sample.
Reports the estimate and the 2.5% and 97.5% percentiles for scorecard, benchmark and
challenger AUC and KS, the gaps (scorecard minus benchmark), and the challenger gaps
(challenger minus scorecard).

Seed and split: random seed 42 for the resamples. The split is by issue date (see make_split.py).

Run command: python src/bootstrap.py

Output:

                        measure  estimate    2.5%  97.5%
                 scorecard AUC    0.6676  0.6654 0.6698
                  scorecard KS    0.2431  0.2394 0.2476
                 benchmark AUC    0.6654  0.6633 0.6675
                  benchmark KS    0.2451  0.2415 0.2490
                challenger AUC    0.6703  0.6682 0.6725
                 challenger KS    0.2475  0.2440 0.2520
                       AUC gap    0.0022  0.0009 0.0034
                        KS gap   -0.0020 -0.0050 0.0016
challenger minus scorecard AUC    0.0027  0.0023 0.0032
 challenger minus scorecard KS    0.0044  0.0028 0.0066
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, roc_curve

from binning import BAD_STATUSES
from challenger import encode, fit_final
from clean import add_derived_columns
from make_split import test, train
from scorecard import apply_woe, fit_woe

SEED = 42
N_RESAMPLES = 1000
CHALLENGER_PARAMS = {"learning_rate": 0.05, "max_depth": 3, "max_iter": 100}


def auc_and_ks(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return roc_auc_score(y, score), (tpr - fpr).max()


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    woe_test = apply_woe(test_d, fitted)
    y_train = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    y_test = test_d["loan_status"].isin(BAD_STATUSES).astype(int).to_numpy()

    model = sm.Logit(y_train, sm.add_constant(woe_train)).fit(disp=False)
    bench = sm.Logit(y_train, sm.add_constant(woe_train[["int_rate"]])).fit(disp=False)
    score = model.predict(sm.add_constant(woe_test)).to_numpy()
    bench_score = bench.predict(sm.add_constant(woe_test[["int_rate"]])).to_numpy()
    challenger_model, challenger_levels = fit_final(train, CHALLENGER_PARAMS)
    chal_score = challenger_model.predict_proba(encode(test, challenger_levels))[:, 1]

    sc_auc, sc_ks = auc_and_ks(y_test, score)
    bm_auc, bm_ks = auc_and_ks(y_test, bench_score)
    ch_auc, ch_ks = auc_and_ks(y_test, chal_score)
    estimates = {
        "scorecard AUC": sc_auc,
        "scorecard KS": sc_ks,
        "benchmark AUC": bm_auc,
        "benchmark KS": bm_ks,
        "challenger AUC": ch_auc,
        "challenger KS": ch_ks,
        "AUC gap": sc_auc - bm_auc,
        "KS gap": sc_ks - bm_ks,
        "challenger minus scorecard AUC": ch_auc - sc_auc,
        "challenger minus scorecard KS": ch_ks - sc_ks,
    }

    rng = np.random.default_rng(SEED)
    n = len(y_test)
    samples = {name: [] for name in estimates}
    for _ in range(N_RESAMPLES):
        idx = rng.integers(0, n, n)
        y_b = y_test[idx]
        s_auc, s_ks = auc_and_ks(y_b, score[idx])
        b_auc, b_ks = auc_and_ks(y_b, bench_score[idx])
        c_auc, c_ks = auc_and_ks(y_b, chal_score[idx])
        samples["scorecard AUC"].append(s_auc)
        samples["scorecard KS"].append(s_ks)
        samples["benchmark AUC"].append(b_auc)
        samples["benchmark KS"].append(b_ks)
        samples["challenger AUC"].append(c_auc)
        samples["challenger KS"].append(c_ks)
        samples["AUC gap"].append(s_auc - b_auc)
        samples["KS gap"].append(s_ks - b_ks)
        samples["challenger minus scorecard AUC"].append(c_auc - s_auc)
        samples["challenger minus scorecard KS"].append(c_ks - s_ks)

    rows = []
    for name, values in samples.items():
        low, high = np.percentile(values, [2.5, 97.5])
        rows.append((name, round(estimates[name], 4), round(low, 4), round(high, 4)))
    print(
        pd.DataFrame(rows, columns=["measure", "estimate", "2.5%", "97.5%"]).to_string(
            index=False
        )
    )
