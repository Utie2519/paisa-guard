# 🛡️ Paisa Guard — fraud detection with a cost slider

**Problem A3.** A fraud model that reports accuracy is useless: at a 0.17% fraud
rate, "never fraud" scores 99.83%. A fraud model that reports PR-AUC off a
shuffled split is worse than useless, because the number looks defensible and
is not. This repo builds the model, and spends most of its effort proving how
much the usual shortcuts inflate it.

- **Live demo:** _<add your URL here after deploying>_
- **Dataset:** ULB / Worldline credit-card transactions — 284,807 transactions
  over 48 hours, 492 frauds (0.172%).

---

## Run it in three commands

```bash
pip install -r requirements.txt          # 1. deps
python scripts/download_data.py          # 2. fetch the dataset from OpenML
python scripts/train.py && streamlit run app.py   # 3. train + serve
```

To reproduce the leakage table as well:

```bash
pip install -r requirements-dev.txt && python scripts/run_leakage_study.py
```

No dataset is committed. No API key is needed. No login anywhere.

---

## The trap, and what it is worth

> *"A random split lets the model peek at the future, and some columns give
> away the label. Use a time-based split and explain which columns leak."*

Four distinct leaks were found and measured. Full table and reasoning:
**[`reports/leakage.md`](reports/leakage.md)**. The method:

- **POOL** = day 1 (hours 0–24). Every model in the study trains in here.
- **REFERENCE** = day 2 (hours 24–48). *No model in the study ever trains on it.*

Each flawed setup reports two numbers — what it would publish, and what the same
fitted model actually achieves on the untouched reference set. Model,
hyperparameters, features and reference set are held fixed, so each gap is
attributable to exactly one mistake.

| # | Mistake | Why it inflates the number |
|---|---------|----------------------------|
| **E1** | Shuffled split | Card fraud arrives in bursts. Shuffle, and half a burst trains the model while the other half tests it. |
| **E1b** | Shuffled *whole file* | The textbook version. Has no honest comparison left by construction — nothing is held out. |
| **E2** | Duplicate rows kept | 9,144 redundant copies exist, but only 32 of them are fraud rows — which is why the measured effect is small. See the table. |
| **E3** | Raw `Time` as a feature | `Time` is "seconds since the first row of this file" — a row index wearing a unit. There is no second 40,000 of next Tuesday. |
| **E4** | SMOTE before splitting | Synthetic minority rows interpolate between neighbours, so test rows get built out of train rows. |
| **E5** | Scaler fitted before splitting | The transform applied to day 1 encodes day 2's mean and variance. Small, undisclosed, still wrong. |

**Time *of day* is kept, and raw `Time` is not.** That distinction is the whole
test: will this value still mean the same thing tomorrow? Hour-of-day will.
"Seconds since the start of a 2013 export" will not.

The guard against regression is in [`tests/test_no_leakage.py`](tests/test_no_leakage.py):
it asserts the splits do not overlap in time, that no transaction pattern spans
train and test, that `time_raw` is unreachable from the honest feature set, and
that features are row-independent.

---

## Results

Full table: **[`reports/results.md`](reports/results.md)**. Test set is day 2,
held out chronologically and scored **once**. Thresholds were chosen on the
validation slice (end of day 1) and frozen before test was touched.

<!-- RESULTS_TABLE_START -->
| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | ECE |
|-------|------|--------|--------|------------------|-----|
| `gbdt` | **shipped** | **0.7434** | 0.681–0.805 | 0.771 | 0.0006 |
| `logistic` | baseline | **0.5392** | 0.465–0.613 | 0.677 | 0.0006 |
| `isolation_forest` | baseline | **0.0972** | 0.067–0.141 | 0.149 | 0.0021 |
| `rule_amount` | baseline | **0.0018** | 0.001–0.003 | 0.000 | 0.0009 |
<!-- RESULTS_TABLE_END -->

Baselines, as the brief requires at least two:

| Baseline | What it is |
|----------|------------|
| `rule_amount` | Flag by transaction amount, with the threshold **and its direction** fitted on validation. Card-testing fraud uses *small* amounts, so a rule hard-coded to "block big transactions" would be a straw man. |
| `isolation_forest` | Unsupervised anomaly detection, given no labels. Included because "fraud is rare, so use anomaly detection" is the standard suggestion, and it deserves a number rather than a dismissal. |
| `logistic` | Linear, class-weighted, scaler inside the pipeline. |
| *refund all fraud* | Block nobody. The cost floor any model must beat. |
| *block everything* | The other extreme, for scale. |

Metrics are PR-AUC with a bootstrap 95% CI, and recall at a fixed 0.1%
false-positive rate. ROC-AUC appears only because reviewers look for it; it sits
near 1 even for the useless rows, which is the argument against leading with it.

---

## The cost slider

A threshold is a business decision wearing a number. The app exposes it:

- **cost of blocking a genuine customer** (support contact, abandoned basket, goodwill)
- **fixed cost per missed fraud**, on top of the refunded transaction amount
- **review capacity**, flags per 1,000 — a threshold you cannot staff is not deployable whatever it does to expected cost

Move them and the recommended threshold, fraud caught, flag rate and total cost
all update against day-2 data.

One detail that matters: the committed demo sample keeps **every** fraud from day
2 plus a random slice of genuine rows, which enriches it to roughly 1% fraud
against a true 0.17%. The cost curve therefore weights each sampled genuine row
by the inverse sampling fraction. Without that weight the app recommends a
threshold roughly an order of magnitude too low. It was found by a failing test,
not by inspection.

---

## What failed

Honest notes, in the order they happened.

**1. My first leakage experiment was itself invalid.** Version one scored each
flawed setup on its *own* test split and compared PR-AUCs. That mixes "leakage"
with "different test set, different size, different fraud count". The synthetic
smoke run caught it: the shuffled split scored *lower* than honest, which is not
how leakage behaves. Rewritten around a single untouched reference set
(commit `c6efcc8`). The irony of shipping a leakage study with a methodology bug
in it is not lost on me, and it is the main reason the reference-set design is
spelled out at the top of `leakage.md`.

**2. The app's cost curve was computed at the wrong fraud rate.** See above. A
test asserting "the slider changes the threshold" failed, and the reason it
failed was not the slider.

**3. `cost_curve` sampled thresholds from quantiles 0.90–0.99999.** Fine for a
diffuse score distribution, broken for a well-separated one: those quantiles
collapse onto a few near-identical values and the recommended threshold stops
responding to the inputs at all. Now drawn from evenly-spaced distinct observed
scores.

**4. The synthetic fixture did not reproduce the `Time` leak.** The fixture
exists so `pytest` runs without a 144 MB download, and was built to carry the
same structural hazards (fraud bursts, duplicate rows, skewed amounts). It
reproduced three of the four. Permutation importance showed `time_raw` getting
*zero* importance — 12 bursts spread loosely over 48 hours give a depth-4 tree
nothing to latch onto. The column was present and reaching the model (35
features vs 34, verified); there was simply no signal in it. Fixed by tightening
the bursts to 6 of roughly ten minutes each, which is also the more realistic
shape — a card-testing attack is minutes long, so the loose version was the
unrealistic one.

**5. I diagnosed a bug that did not exist.** E2 (`duplicates_kept`) came back
with a *true* PR-AUC far above the honest reference, which is impossible for a
setup that is supposed to be worse. My hypothesis: a duplicate of a day-2
transaction sitting in day 1 would mean training on an exact copy of a reference
row, contaminating the one thing holding the study together. I built a guard
(`_strip_reference_patterns`, `_assert_reference_clean`) — and it removed
nothing, because de-duplication keeps the *earliest* copy, so any pattern in
both days has its day-2 copy dropped and never enters the reference set.

Re-running E1 and E2 across five seeds found the actual cause: with 38 training
frauds, the same experiment swings **0.27–0.61 PR-AUC** between seeds. E2's mean
was in fact *lower* than E1's. The gap I was explaining was noise.

Two things came out of it. The guard stayed — it is cheap, it is correct, and it
will fire if the data ever changes shape. And every random-split setup is now
repeated over multiple seeds and reported as mean [min–max], because a leakage
table whose rows cannot be told apart from resampling noise proves nothing. The
bands are printed next to the means for exactly that reason.

**6. A test accused the cost model of being backwards. The test was wrong.**
On the first real-data run the slider test failed with a specific and alarming
message: raising the false-positive cost 100x had *lowered* the recommended
threshold, "the cost model has its sign backwards". It had not. When the cost
model was rescaled into euros the slider range was narrowed to 1-500, but the
test still fed it 5000. Streamlit clamped the out-of-range value, the threshold
moved the other way, and the test reported a bug that did not exist.

Checked directly, `pick_threshold` is strictly monotone in the false-positive
cost: at a cost of 1 it recommends a 0.85% threshold (12.5 flags per 1,000, 93%
recall), and by a cost of 25 it has moved to 99.68% (1.3 flags per 1,000, 46%
recall).

The test now reads the slider's own `min` and `max` instead of hard-coding
values, and asserts that each value actually landed before drawing any
conclusion from it. A test that cannot see its own inputs apply can produce a
confident, specific, false diagnosis, which is worse than having no test,
because you act on it.

**7. Reason codes are occlusion, not SHAP.** Single-feature occlusion against
the training median: one batched predict call, exact rather than sampled, and
explainable end to end. The cost is that it understates features that only
matter jointly and the contributions do not sum to the prediction. For showing
an analyst *a* reason that is a fair trade; for a regulatory adverse-action
notice it is not, and the model card says so.

**8. `cv="prefit"` was removed in scikit-learn 1.6.** Calibration now tries
`FrozenEstimator` and falls back, so the repo installs on whatever a free host
resolves.

**9. Not attempted.** No per-card velocity features — the dataset has no card
identifier, so any such feature would have to be invented. No retraining
trigger (the stretch goal): two days of data cannot demonstrate drift, so a
trigger built on it would be theatre. The drift panel is labelled a sanity
check, not monitoring, for the same reason.

---

## Limitations

In the app under **Honesty & limits → Model card**, and in
[`reports/model_card.md`](reports/model_card.md). The short version: the
features are anonymised PCA components, so **the model cannot be audited for
proxy discrimination at all**, and the reason codes name patterns rather than
causes. The data is 48 hours of European card transactions from 2013; nothing
here transfers to Indian mobile-money fraud without being rebuilt on that data,
whatever the app is called. The honest test set holds about a hundred frauds, so
every interval is wide and small differences between models are not real.

---

## Layout

```
app.py                        the web page (4 tabs)
src/data.py                   loading; every splitting rule, in one auditable place
src/features.py               HONEST_FEATURES vs LEAKY_FEATURES
src/metrics.py                PR-AUC + bootstrap CI, recall@FPR, ECE, cost curve
src/models.py                 baselines, GBDT, calibration, reason codes
scripts/download_data.py      fetch from OpenML (or --csv a Kaggle download)
scripts/train.py              train, calibrate, pick threshold, write reports/
scripts/run_leakage_study.py  the four leaks, measured
scripts/make_synthetic_fixture.py   offline fixture for tests (never a result)
tests/                        leakage guards + headless app render tests
reports/                      generated tables, committed for review
```

## Deployment

Built for **Streamlit Community Cloud** — point it at this repo, main branch,
`app.py`. `Procfile` and `render.yaml` are included for Render.

> **Free-tier note, as the brief asks:** Streamlit Community Cloud sleeps after
> extended inactivity and takes roughly 30–60 seconds to wake. Once awake the
> page loads in a few seconds: the model is 128 KB and the demo sample 672 KB,
> both committed, so nothing is downloaded or trained at request time.

## AI assistance disclosure

> **Aditya — edit this to match what you actually did before submitting. The
> brief requires the disclosure to be accurate, and you have to be able to
> explain every line in the interview.**

Claude (Anthropic) was used for: scaffolding the repo, drafting the module and
test code, and writing documentation. Specific things it caught or changed that
are worth being able to discuss:

- the invalid first version of the leakage study, and the reference-set redesign
- the fraud-enrichment bug in the app's cost curve
- the threshold-candidate collapse on bimodal score distributions
- the seed-variance finding that turned a confident single-seed conclusion into
  a noise band
- the `AmountRule` direction fix (a baseline that is wrong about its own
  direction is a straw man)

Every design decision in the leakage study — what counts as a leak, which
reference set, what gets reported — should be one you can defend yourself.
Read `reports/leakage.md` and `src/data.py` closely before the interview; they
are what you will be asked about.

## Licence

MIT. Dataset © ULB Machine Learning Group / Worldline, released for public
research use.
