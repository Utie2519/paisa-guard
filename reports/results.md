# Honest evaluation

Test set = **day 2 of the dataset**, held out chronologically and scored
exactly once. Thresholds were chosen on the validation slice (end of day 1)
and frozen before test was touched.

| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | Precision there | ROC-AUC | ECE | Fit (s) |
|-------|------|--------|--------|------------------|-----------------|---------|-----|---------|
| `logistic` | baseline | **0.9435** | 0.888–0.989 | 0.955 | 0.583 | 0.9997 | 0.0004 | 0.8 |
| `gbdt` | **shipped** | **0.9371** | 0.879–0.985 | 0.955 | 0.583 | 0.9996 | 0.0002 | 3.7 |
| `rule_amount` | baseline | **0.0014** | 0.001–0.002 | 0.000 | 0.000 | 0.4383 | 0.0016 | 0.7 |
| `isolation_forest` | baseline | **0.0008** | 0.001–0.001 | 0.000 | 0.000 | 0.0182 | 0.0264 | 1.5 |

ROC-AUC is in the table only because reviewers expect it. It is close to 1
for every row including the ones that are useless, which is the argument
for not leading with it.

## Does the model beat doing nothing?

The question a bank asks. Costs are on the test set, with a missed fraud
costing the transaction amount and a blocked genuine customer costing a
flat 500.

| Policy | Total cost on test |
|--------|--------------------|
| Refund all fraud, block nobody | 2,248 |
| Block every transaction | 14,849,000 |
| **Model at the chosen threshold** | **1,069** |

## Headline, stated carefully

- PR-AUC **0.9371** (95% CI 0.879–0.985)
- Recall **95.5%** of frauds while blocking at most 1 in 1000 genuine transactions
- Expected calibration error **0.0002**

The interval is wide because the honest test set contains only
44 frauds. Any quote to three decimal places
without that interval is overstating what this data can support.

See [leakage.md](leakage.md) for what these numbers look like when the
split is done wrong.
