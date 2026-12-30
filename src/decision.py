"""Decision view for the scorecard: approval rate against bad rate at candidate cut-offs.

Fits on 2008-2013 training loans and scores the 2014-2015 test loans, as in validate.py.
For each approval rate, approves the lowest predicted-PD share of test loans and reports the
PD cut-off at that point, the bad rate among approved loans, and the share of all bad loans
declined. The same measures are shown for the int_rate benchmark at the same approval rate.
The scorecard under-predicts 2015 defaults by about 4 points (see validate.py), so the PD
cut-offs are biased low.

Seed and split: none. The model is deterministic. The split is by issue date (see make_split.py).

Run command: python src/decision.py

Output:

test bad rate 0.1445
 approval rate  PD cut-off  bad rate approved  bads declined  benchmark bad rate approved  benchmark bads declined
           0.1      0.0428             0.0377         0.9739                       0.0456                   0.9684
           0.2      0.0580             0.0505         0.9301                       0.0521                   0.9279
           0.3      0.0721             0.0632         0.8688                       0.0639                   0.8672
           0.4      0.0860             0.0746         0.7936                       0.0737                   0.7960
           0.5      0.1001             0.0849         0.7063                       0.0852                   0.7051
           0.6      0.1161             0.0950         0.6057                       0.0980                   0.5930
           0.7      0.1353             0.1054         0.4895                       0.1078                   0.4778
           0.8      0.1607             0.1170         0.3524                       0.1181                   0.3464
           0.9      0.2002             0.1292         0.1950                       0.1303                   0.1883
           1.0      0.4666             0.1445         0.0000                       0.1445                   0.0000

Comments:

The test bad rate is 14.45%. The scorecard's approved bad rate is lower than the benchmark's by 0.1 to 0.8 points at
approval rates from 10% to 30% and from 60% to 90%. At 40% and 50% the two are level. The gap is small and matches
the 0.002 AUC gap. The PD cut-offs carry the 2015 under-prediction described above, so the realised bad rates are
the figures to use.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

from binning import BAD_STATUSES
from clean import add_derived_columns
from make_split import test, train
from scorecard import apply_woe, fit_woe

APPROVAL_RATES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def approve_lowest_risk(score, rate):
    n_approve = round(rate * len(score))
    order = np.argsort(score, kind="stable")
    approved = np.zeros(len(score), dtype=bool)
    approved[order[:n_approve]] = True
    cutoff = score[order[n_approve - 1]]
    return approved, cutoff


def decision_row(y, score, bench_score, rate):
    approved, cutoff = approve_lowest_risk(score, rate)
    bench_approved, _ = approve_lowest_risk(bench_score, rate)
    total_bad = y.sum()
    return {
        "approval rate": rate,
        "PD cut-off": cutoff,
        "bad rate approved": y[approved].mean(),
        "bads declined": y[~approved].sum() / total_bad,
        "benchmark bad rate approved": y[bench_approved].mean(),
        "benchmark bads declined": y[~bench_approved].sum() / total_bad,
    }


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

    print(f"test bad rate {y_test.mean():.4f}")
    table = pd.DataFrame(
        [decision_row(y_test, score, bench_score, rate) for rate in APPROVAL_RATES]
    )
    print(table.round(4).to_string(index=False))
