"""Survival analysis of time to default with early payoff as a competing event.

Time origin is the issue date. Durations are whole months, capped at 36 and floored at 1.
A charged-off loan's duration runs to its last payment, which is at or before the charge-off,
so it understates time to default. Loans with no last payment date (all 184 in training were
Charged Off) get a duration of zero, raised to the 1-month floor.

Events: 1 is default (Charged Off), 2 is early payoff (Fully Paid before 35.5 months), and 0 is
censored (Fully Paid at the end of the term).

Cumulative default uses the Aalen-Johansen estimator, which treats early payoff as a competing
event. Kaplan-Meier treats early payoff as censoring, which overstates default because early
payoffs are low-risk loans. The Cox model is cause-specific: early payoffs are treated as censored.

Check: cumulative default at 36 months should be close to the bad rates in validate.py
(12.43% training, 14.45% test).

Seed and split: none. The model is deterministic. The split is by issue date (see make_split.py).

Run command: python src/survival.py

Output:

default: train 21463, test 64363; paid early: train 91657, test 251947
cumulative default (Aalen-Johansen, early payoff as competing event)
split  12 months  24 months  36 months
train     0.0447     0.0954     0.1243
 test     0.0505     0.1120     0.1445
Cox model on training WoE features (cause-specific)
                  coef  exp(coef)       p
covariate
int_rate       -0.8236     0.4389  0.0000
annual_inc     -0.6314     0.5318  0.0000
dti            -0.3693     0.6912  0.0000
inq_last_6mths -0.7698     0.4631  0.0000
revol_util      0.0373     1.0380  0.3624
home_ownership -0.1828     0.8329  0.0000
purpose        -0.6121     0.5422  0.0000
concordance on test: Cox 0.6693, scorecard score 0.6652
test loans by scorecard quintile (1 is lowest predicted PD)
 quintile  mean predicted PD  default at 36 months
        1             0.0424                0.0505
        2             0.0720                0.0986
        3             0.1004                0.1357
        4             0.1363                0.1831
        5             0.2101                0.2546
"""

import pandas as pd
import statsmodels.api as sm
from lifelines import AalenJohansenFitter, CoxPHFitter
from lifelines.utils import concordance_index

from binning import BAD_STATUSES
from clean import add_derived_columns
from make_split import test, train
from scorecard import apply_woe, fit_woe

HORIZON_MONTHS = 36
EARLY_PAYOFF_MONTHS = 35.5
DAYS_PER_MONTH = 30.44
DEFAULT = 1
EARLY_PAYOFF = 2


def survival_frame(df):
    last = pd.to_datetime(df["last_pymnt_d"], format="%b-%Y")
    months = ((last - df["issue_d"]).dt.days / DAYS_PER_MONTH).fillna(0)
    duration = months.round().clip(lower=1, upper=HORIZON_MONTHS)
    bad = df["loan_status"].isin(BAD_STATUSES)
    paid_early = df["loan_status"].eq("Fully Paid") & (months < EARLY_PAYOFF_MONTHS)
    event = pd.Series(0, index=df.index)
    event[bad] = DEFAULT
    event[paid_early] = EARLY_PAYOFF
    return pd.DataFrame({"duration": duration, "event": event}, index=df.index)


def cumulative_default(durations, events, times):
    aj = AalenJohansenFitter(calculate_variance=False).fit(
        durations, events, event_of_interest=DEFAULT
    )
    cif = aj.cumulative_density_.iloc[:, 0]
    return [cif[cif.index <= t].iloc[-1] for t in times]


if __name__ == "__main__":
    train_d = add_derived_columns(train)
    test_d = add_derived_columns(test)
    fitted = fit_woe(train_d)
    woe_train = apply_woe(train_d, fitted)
    woe_test = apply_woe(test_d, fitted)
    y_train = train_d["loan_status"].isin(BAD_STATUSES).astype(int)

    model = sm.Logit(y_train, sm.add_constant(woe_train)).fit(disp=False)
    score = model.predict(sm.add_constant(woe_test)).to_numpy()

    surv_train = survival_frame(train_d)
    surv_test = survival_frame(test_d)
    print(
        f"default: train {(surv_train['event'] == DEFAULT).sum()}, "
        f"test {(surv_test['event'] == DEFAULT).sum()}; "
        f"paid early: train {(surv_train['event'] == EARLY_PAYOFF).sum()}, "
        f"test {(surv_test['event'] == EARLY_PAYOFF).sum()}"
    )

    times = [12, 24, 36]
    rows = []
    for name, s in [("train", surv_train), ("test", surv_test)]:
        values = cumulative_default(s["duration"], s["event"], times)
        rows.append(
            {"split": name, **{f"{t} months": v for t, v in zip(times, values)}}
        )
    print("cumulative default (Aalen-Johansen, early payoff as competing event)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    cph = CoxPHFitter().fit(
        woe_train.assign(
            duration=surv_train["duration"],
            event=(surv_train["event"] == DEFAULT).astype(int),
        ),
        duration_col="duration",
        event_col="event",
    )
    print("Cox model on training WoE features (cause-specific)")
    print(cph.summary[["coef", "exp(coef)", "p"]].round(4).to_string())

    default_test = (surv_test["event"] == DEFAULT).astype(int).to_numpy()
    partial = cph.predict_partial_hazard(woe_test).to_numpy()
    cox_c = concordance_index(surv_test["duration"], -partial, default_test)
    score_c = concordance_index(surv_test["duration"], -score, default_test)
    print(f"concordance on test: Cox {cox_c:.4f}, scorecard score {score_c:.4f}")

    quintile = pd.qcut(score, 5, labels=False)
    durations = surv_test["duration"].to_numpy()
    events = surv_test["event"].to_numpy()
    rows = []
    for q in range(5):
        mask = quintile == q
        (value,) = cumulative_default(durations[mask], events[mask], [HORIZON_MONTHS])
        rows.append(
            {
                "quintile": q + 1,
                "mean predicted PD": score[mask].mean(),
                "default at 36 months": value,
            }
        )
    print("test loans by scorecard quintile (1 is lowest predicted PD)")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
