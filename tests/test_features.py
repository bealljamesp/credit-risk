import features
from load_loans import ISSUE_COLUMNS

POST_ORIGINATION = {
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "pymnt_plan",
}
POST_ORIGINATION_PREFIXES = ("hardship_", "settlement_", "debt_settlement_")


def test_features_come_from_loaded_columns():
    assert set(features.FEATURE_COLUMNS) <= set(ISSUE_COLUMNS)


def test_no_post_origination_fields():
    assert not set(features.FEATURE_COLUMNS) & POST_ORIGINATION


def test_no_post_origination_prefixes():
    for column in features.FEATURE_COLUMNS:
        assert not column.startswith(POST_ORIGINATION_PREFIXES)


def test_identifier_outcome_and_snapshot_are_not_features():
    for column in ("id", "term", "issue_d", "loan_status"):
        assert column not in features.FEATURE_COLUMNS
