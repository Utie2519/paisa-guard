# Model card — Paisa Guard

**Version 0.1** · `HistGradientBoostingClassifier` · trained on the ULB /
Worldline credit-card dataset (284,807 transactions over 48 hours, September
2013, European cardholders).

## What it does

Scores a card transaction for fraud risk and converts that score into an
allow / review / block decision using an explicit cost model. Returns the three
features that moved the score most.

## What it is for

A demonstration of *method* — chronological validation, calibrated
probabilities, and a decision rule tied to money. It is not a production fraud
system and must not be used to decide real transactions.

## Where it will be wrong

**The features are anonymised, so nobody can audit them.** `V1`–`V28` are PCA
components of the original (confidential) fields. Nobody — including whoever
built this — can say what `V14` represents. That means:

- the reason codes name patterns, not causes. "Anonymised pattern V14 raises
  risk" is not an explanation a customer can act on, and would not satisfy an
  adverse-action requirement under lending or consumer-credit rules.
- the model cannot be checked for proxy discrimination. If one of these
  components correlates with a protected characteristic, there is no way to
  detect it from this data. For a real deployment this alone is disqualifying.

**Two days is not a sample of anything.** The data covers 48 hours in 2013.
Payment fraud in 2026 is a different problem — different rails, different attack
tooling, UPI and card-not-present patterns the data has never seen. Nothing
here transfers to Indian mobile-money fraud without being rebuilt on that data,
whatever the app is called.

**The test set has about a hundred frauds.** Every interval in the results
table is wide, and small differences between models are not real. The
confidence intervals are reported for exactly this reason.

**Calibration is fitted on one 7-hour window.** It holds for day 2. It would
need refitting on any new period, and the cost numbers are only as good as the
calibration beneath them.

**The cost model is a simplification.** A blocked genuine customer costs a flat
amount, which is wrong: losing a new customer on their first transaction is not
the same as inconveniencing a 10-year cardholder. A missed fraud costs the
transaction amount, which ignores chargeback fees, investigation time and
regulatory exposure. The slider exists so the user can substitute their own
figures; the defaults are illustrative.

**No per-card history.** The dataset has no card or account identifier, so the
features that matter most in real fraud detection — velocity, deviation from
a card's own behaviour, merchant history — cannot be built. Any claim about how
this model would perform with those features is speculation.

**The drift panel is a sanity check, not monitoring.** It compares day 1 with
day 2 and reconstructs the reference distribution from stored summary
statistics, so its PSI column is approximate.

## When it is likely to be wrong, specifically

- On transaction types absent from the training window.
- On amounts far above the training range — tree models extrapolate as a flat
  line, so a transaction 10× larger than anything seen is scored as if it were
  at the edge of the training data.
- During an attack pattern that begins after the training cut-off. This is the
  normal case in fraud, and it is why the drift panel exists.
- On any population other than the one in the data: European card-present and
  card-not-present transactions, 2013.

## What was measured, and how

- Split: chronological. Train = hours 0–16.8, validation = 16.8–24, test = day 2.
- Duplicates removed before splitting: 9,144 redundant copies across 5,149
  distinct patterns, of which only 32 are fraud rows. Note this counts rows
  identical in `V1..V28` and `Amount` while *ignoring* `Time`; counting `Time`
  too gives the commonly quoted figure of 1,081. The looser definition is the
  right one here, because the same transaction pattern at a different second is
  still the same pattern as far as the model is concerned.
- Raw `Time` excluded from the feature set; time *of day* retained.
- All preprocessing fitted inside the training fold via a `Pipeline`.
- Threshold chosen on validation under the cost model, then frozen.
- Test scored once.

The cost of getting any of those wrong is quantified in
[`leakage.md`](leakage.md).

## Baselines it is compared against

A fitted amount rule, an unsupervised Isolation Forest, and logistic
regression — plus two policy baselines, "refund all fraud" and "block
everything", because a model that cannot beat doing nothing is not worth
deploying.

## Licence and provenance

Dataset: ULB Machine Learning Group / Worldline, released for public research
use. Code: MIT.
