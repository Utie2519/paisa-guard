# Honest evaluation

Test set = **day 2 of the dataset**, held out chronologically and scored
exactly once. Thresholds were chosen on the validation slice (end of day 1)
and frozen before test was touched.

| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | Precision there | ROC-AUC | ECE | Fit (s) |
|-------|------|--------|--------|------------------|-----------------|---------|-----|---------|
| `gbdt` | **shipped** | **0.7434** | 0.681–0.805 | 0.771 | 0.533 | 0.9761 | 0.0006 | 4.8 |
| `logistic` | baseline | **0.5392** | 0.465–0.613 | 0.677 | 0.500 | 0.9363 | 0.0006 | 5.5 |
| `isolation_forest` | baseline | **0.0972** | 0.067–0.141 | 0.149 | 0.181 | 0.9593 | 0.0021 | 7.3 |
| `rule_amount` | baseline | **0.0018** | 0.001–0.003 | 0.000 | 0.000 | 0.4302 | 0.0009 | 4.5 |

ROC-AUC is in the table only because reviewers expect it. It is close to 1
for every row including the ones that are useless, which is the argument
for not leading with it.

## Does the model beat doing nothing?

The question a bank asks. Costs are on the test set, with a missed fraud
costing the transaction amount and a blocked genuine customer costing a
flat 25.

| Policy | Total cost on test |
|--------|--------------------|
| Refund all fraud, block nobody | 26,122 |
| Block every transaction | 3,381,150 |
| **Model at the chosen threshold** | **16,864** |

## Headline, stated carefully

- PR-AUC **0.7434** (95% CI 0.681–0.805)
- Recall **77.1%** of frauds while blocking at most 1 in 1000 genuine transactions
- Expected calibration error **0.0006**

The interval is wide because the honest test set contains only
201 frauds. Any quote to three decimal places
without that interval is overstating what this data can support.

See [leakage.md](leakage.md) for what these numbers look like when the
split is done wrong.
