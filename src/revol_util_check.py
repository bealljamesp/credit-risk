"""Checks why revol_util points in opposite directions in the scorecard and the Cox model.

Fits revol_util alone in the logistic scorecard and in the cause-specific Cox model on training
loans. Then tests whether revol_util predicts early payoff among fully paid loans, since early
payoff is censored in the Cox model and is not a default in either model.

Seed and split: none. The model is deterministic. The split is by issue date (see make_split.py).

Run command: python src/revol_util_check.py

Output:
(paste the exact output from the run here)
"""

import statsmodels.api as sm
from lifelines import CoxPHFitter

from binning import BAD_STATUSES
from clean import add_derived_columns
from make_split import train
from scorecard import apply_woe, fit_woe
from survival import DEFAULT, EARLY_PAYOFF, survival_frame

if __name__ == "__main__":
    train_d = add_derived_columns(train)
    fitted = fit_woe(train_d)
    woe = apply_woe(train_d, fitted)
    y = train_d["loan_status"].isin(BAD_STATUSES).astype(int)
    surv = survival_frame(train_d)

    logit = sm.Logit(y, sm.add_constant(woe[["revol_util"]])).fit(disp=False)
    print(
        "logistic, revol_util alone: coef",
        round(logit.params["revol_util"], 4),
        "p",
        round(logit.pvalues["revol_util"], 4),
    )

    cox = CoxPHFitter().fit(
        woe[["revol_util"]].assign(
            duration=surv["duration"],
            event=(surv["event"] == DEFAULT).astype(int),
        ),
        duration_col="duration",
        event_col="event",
    )
    row = cox.summary.loc["revol_util"]
    print("Cox, revol_util alone: coef", round(row["coef"], 4), "p", round(row["p"], 4))

    paid = train_d["loan_status"].eq("Fully Paid")
    paid_early = (surv["event"] == EARLY_PAYOFF)[paid].astype(int)
    early = sm.Logit(paid_early, sm.add_constant(woe.loc[paid, ["revol_util"]])).fit(
        disp=False
    )
    print(
        "early payoff among fully paid, revol_util alone: coef",
        round(early.params["revol_util"], 4),
        "p",
        round(early.pvalues["revol_util"], 4),
    )
