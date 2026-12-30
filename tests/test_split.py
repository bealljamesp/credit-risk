import make_split


def test_train_and_test_do_not_overlap():
    shared = set(make_split.train.index) & set(make_split.test.index)
    assert len(shared) == 0


def test_every_training_loan_is_issued_before_every_test_loan():
    assert make_split.train["issue_d"].max() < make_split.test["issue_d"].min()


def test_only_resolved_36_month_loans():
    for part in (make_split.train, make_split.test):
        assert set(part["term"]) == {"36 months"}
        assert set(part["loan_status"]) <= {"Fully Paid", "Charged Off", "Default"}


def test_2007_loans_are_dropped():
    assert make_split.train["issue_d"].dt.year.min() >= 2008
    assert make_split.test["issue_d"].dt.year.max() <= 2015
