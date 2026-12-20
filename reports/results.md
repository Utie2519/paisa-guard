> ## ⚠️ THESE NUMBERS ARE NOT RESULTS
> 
> This file was generated from the **synthetic fixture** in
> `scripts/make_synthetic_fixture.py`, not the real dataset. The fixture
> exists so the test suite runs without a 144 MB download. Its numbers say
> only that the pipeline executes.
> 
> Regenerate with real data:
> 
> ```bash
> python scripts/download_data.py && python scripts/train.py
> python scripts/run_leakage_study.py
> ```


# Honest evaluation

Test set = **day 2 of the dataset**, held out chronologically and scored
exactly once. Thresholds were chosen on the validation slice (end of day 1)
and frozen before test was touched.

| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | Precision there | ROC-AUC | ECE | Fit (s) |
|-------|------|--------|--------|------------------|-----------------|---------|-----|---------|
| `logistic` | baseline | **0.9682** | 0.941–0.992 | 0.951 | 0.722 | 0.9998 | 0.0009 | 0.8 |
| `gbdt` | **shipped** | **0.6528** | 0.552–0.747 | 0.573 | 0.618 | 0.9954 | 0.0020 | 3.3 |
| `rule_amount` | baseline | **0.0083** | 0.004–0.022 | 0.024 | 0.062 | 0.5762 | 0.0024 | 0.7 |
| `isolation_forest` | baseline | **0.0014** | 0.001–0.002 | 0.000 | 0.000 | 0.0195 | 0.0080 | 1.5 |

ROC-AUC is in the table only because reviewers expect it. It is close to 1
for every row including the ones that are useless, which is the argument
for not leading with it.

## Does the model beat doing nothing?

The question a bank asks. Costs are on the test set, with a missed fraud
costing the transaction amount and a blocked genuine customer costing a
flat 500.

| Policy | Total cost on test |
|--------|--------------------|
| Refund all fraud, block nobody | 3,602 |
| Block every transaction | 14,848,000 |
| **Model at the chosen threshold** | **3,602** |

## Headline, stated carefully

- PR-AUC **0.6528** (95% CI 0.552–0.747)
- Recall **57.3%** of frauds while blocking at most 1 in 1000 genuine transactions
- Expected calibration error **0.0020**

The interval is wide because the honest test set contains only
82 frauds. Any quote to three decimal places
without that interval is overstating what this data can support.

See [leakage.md](leakage.md) for what these numbers look like when the
split is done wrong.
