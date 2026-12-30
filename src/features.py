"""Feature list for the scorecard: columns known at loan origination.

Every feature is known on or before issue_d, the snapshot date for each loan.
Post-origination fields (payments, recoveries, hardship, settlement, last credit
pull) are excluded. Grade and int_rate are Lending Club's own risk signals and are
kept on purpose; the scorecard is reported against a benchmark built on them.
Fields whose timing the dictionary doesn't state are assumed to come from the
credit pull at application. That assumption is recorded in the comments and
checked before the model is final.

Seed and split: not applicable. This module has no randomness and no split.

Run command: none. This is a module, imported by tests and later model code.

Output: not applicable.
"""

FEATURE_COLUMNS = [
    "loan_amnt",  # listed amount at issue (may be reduced before funding)
    "int_rate",  # rate set at listing (Lending Club risk signal; numeric in this file)
    "grade",  # Lending Club risk grade at listing (risk signal)
    "annual_inc",  # self-reported income at registration
    "emp_length",  # employment length at registration (text labels; dictionary says 0-10 years)
    "home_ownership",  # home status at registration or from the credit report
    "purpose",  # borrower-stated loan purpose
    "addr_state",  # state given in the application
    "dti",  # debt-to-income at registration (excludes mortgage and this loan)
    "delinq_2yrs",  # 30+ day delinquencies in the 2 years before the credit pull (pull date not stated)
    "earliest_cr_line",  # month of earliest reported credit line
    "inq_last_6mths",  # inquiries in the 6 months before the credit pull (pull date not stated)
    "open_acc",  # open credit lines in the credit file (timing not stated; assumed at application)
    "pub_rec",  # derogatory public records (timing not stated; assumed at application)
    "revol_bal",  # revolving balance (timing not stated; assumed at application)
    "revol_util",  # revolving utilization at application (numeric; values look like percent)
    "total_acc",  # total credit lines (timing not stated; assumed at application)
]
