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


# The trap, measured

## How this is set up

Every row uses the **same model** (`HistGradientBoostingClassifier`, identical
hyperparameters) and the **same feature set**, except where the *what is wrong*
column says otherwise. The data is split into:

- **POOL** — day 1, hours 0–24: 30,222 rows, 38 frauds. Every model trains in here.
- **REFERENCE** — day 2, hours 24–48: 29,778 rows, 82 frauds. No model in this table trains on it.

So each setup gets two numbers:

- **reported** — what it measures on its own test split: the figure a notebook
  making this mistake would put in its README.
- **true** — the same fitted model scored on the untouched REFERENCE set.

`inflation = reported − true`. Because model, features and reference set are
held fixed, the gap is attributable to one mistake rather than to a pile of
differences.

Setups involving a random split are repeated over 3 seeds and shown as
mean [min–max]. A single-seed number would be indistinguishable from resampling
noise — see *What is still imperfect* below.

| # | Setup | What is wrong | Reported PR-AUC | True PR-AUC (day 2) | Inflation | Seeds |
|---|-------|---------------|-----------------|---------------------|-----------|-------|
| E0 | `honest` | nothing (reference) | 0.6528 | 0.6528 | **+0.0000** | 1 |
| E1 | `random_split` | train holds rows from after its own test period | 0.6910<br><sub>[0.458–0.848]</sub> | 0.7306<br><sub>[0.631–0.904]</sub> | **-0.0396** | 3 |
| E1b | `random_split_whole_file` | nothing is left over to check the claim against | 0.8676<br><sub>[0.792–0.984]</sub> | — *(see note)* | **unmeasurable** | 3 |
| E2 | `duplicates_kept` | identical rows on both sides of the split | 0.3876<br><sub>[0.107–0.934]</sub> | 0.5431<br><sub>[0.318–0.926]</sub> | **-0.1555** | 3 |
| E3 | `leaky_time_col` | raw Time indexes this file, not the clock | 0.6895<br><sub>[0.458–0.843]</sub> | 0.7266<br><sub>[0.634–0.904]</sub> | **-0.0370** | 3 |
| E4 | `smote_before_split` | test rows were synthesised from train rows | 1.0000 | 0.8892 | **+0.1108** | 1 |
| E5 | `scaler_before_split` | the scaler saw day-2 statistics | 0.6528 | 0.6528 | **+0.0000** | 1 |

> **E1b has no true column, and that is the point.** Once day 2 has been
> shuffled into training there is no held-out future left to check the claim
> against. The number is not wrong so much as uncheckable, which is worse: a
> wrong number can be corrected, an uncheckable one gets deployed.

## Duplicate rows in this dataset

Two rows with identical `V1..V28` and `Amount` are the same transaction pattern
— the V columns are PCA components of the original (confidential) features.

| Quantity | Count |
|----------|-------|
| n rows | 60,600 |
| n rows in a duplicate group | 1,200 |
| n redundant copies | 600 |
| n duplicate groups | 600 |
| n fraud rows in a duplicate group | 0 |

## What the measurements actually showed

**Materially inflated the headline** (0.05 PR-AUC or more):

- **E4** (`smote_before_split`) +0.1108

**Did not measurably move it** (under 0.01 on this data):

- **E5** (`scaler_before_split`) +0.0000

That is a real finding, not a gap in the study. A mechanism that is a
genuine hazard in general can still fail to bite on a particular dataset,
and reporting it as though it bit would be the same sin the rest of this
file is about.

**Reported *lower* than the truth** — the opposite of a leak signature:

- **E1** (`random_split`) -0.0396 — but its seed band spans 0.390, so this is inside the noise
- **E2** (`duplicates_kept`) -0.1555 — but its seed band spans 0.827, so this is inside the noise
- **E3** (`leaky_time_col`) -0.0370 — but its seed band spans 0.386, so this is inside the noise

A negative gap does not mean the setup is safe. It means its own test split
happened to be harder, smaller or luckier than the reference, which is its
own argument against trusting a number produced that way.

**Made the model genuinely worse, not just the number prettier:**

- **E2** (`duplicates_kept`): true 0.5431 against an honest 0.6528

This is the case worth understanding. The leak does not merely flatter the
score — the model trained under it is *actually less able* to catch fraud on
unseen data than the honest one. You pay twice: a number you cannot trust,
and a worse model behind it.

## Why each one is wrong

These are the *mechanisms*. Whether each one actually bites on this dataset is
the section above, which is generated from the numbers rather than written in
advance — three of these mechanisms are real and well documented in the
literature, and on this particular data only some of them move the headline.

**E1 — shuffled split.** Card fraud arrives in bursts: one compromised merchant,
or one card-testing script, produces a cluster of similar transactions within
minutes. Shuffle, and half a burst trains the model while the other half tests
it. The model is being asked to recognise an attack it has already met, which
is not the job it will have. In production you fit on everything up to today
and score tomorrow — so that is how it is scored here.

**E1b — shuffled whole file.** The same mistake, done to all 48 hours. This is
the figure most published notebooks on this dataset report.

**E2 — duplicates across the boundary.** On top of E1, exact copies of a row sit
in train and test. That portion of the score is recall of memorised rows.
De-duplicating is not tidying; leaving duplicates in while shuffling inflates
the headline directly.

**E3 — the leaky column.** `Time` is *seconds since the first transaction in this
file* — a row index wearing a unit. Given it, the model learns 'risk is elevated
around second 40,000' and looks good on a shuffled split of the same file.
Deployed, there is no second 40,000 of next Tuesday. Compare the reported column
against E1's (0.6910) to see what the column buys when you cheat,
then look at its true column to see that the gain does not survive contact with
an actual future. Time *of day*, derived from the same column, is legitimate and
is kept — the test is whether the value still means the same thing tomorrow.

**E4 — resampling before splitting.** SMOTE manufactures minority rows by
interpolating between near neighbours. Do it before the split and the test set
is partly built out of the training set. The score then measures a model's
ability to recognise its own training data wearing a hat. Resampling, if used
at all, belongs strictly inside the training fold.

**E5 — preprocessing before splitting.** The mildest of the four and the one
people defend. A `StandardScaler` fitted on all rows encodes day 2's mean and
variance into the transform applied to day 1. The effect here is small — which
is precisely why it survives code review — but 'small and undisclosed' is still
the wrong column in an honest table.

## What this means for the headline

The honest PR-AUC is **0.6528**. Results published on this dataset routinely
quote figures well above it. The gap is not that those models are better.

## What is still imperfect here

- **Read the [min-max] band before the mean.** Where one setup's band overlaps
  another's, the two are not distinguishable on this data, whatever their means
  say. This warning sits next to the table rather than in a footnote because an
  earlier version of this study reported a single-seed gap between E1 and E2 that
  turned out to lie entirely inside the seed-to-seed spread.
- REFERENCE is a single 24-hour block. With roughly a hundred frauds in it, the
  confidence intervals in `leakage.csv` overlap for the milder setups (E5 in
  particular). The direction of each effect is solid; the second decimal place
  is not.
- Two days of data cannot show seasonal or multi-week drift at all. A real
  deployment would backtest over months with a rolling origin.
- E3's true column is scored with `time_raw` present but out of its training
  range, so the tree extrapolates it as a constant. That is realistic — it is
  what would happen in production — but it means E3's true number measures
  'the column became useless', not 'the column became harmful'.

_Generated by `scripts/run_leakage_study.py` in 62s._
