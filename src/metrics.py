"""
Metrics chosen for an imbalanced, cost-asymmetric problem.

Accuracy is banned here. At a 0.17% fraud rate, a model that predicts "never
fraud" scores 99.83% accurate and is worth nothing. The brief says to report
PR-AUC and recall at a fixed false-positive rate, which is right, so those are
what this module computes -- plus the thing a bank actually cares about, which
is money.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)


# --------------------------------------------------------------------------
# Headline metrics
# --------------------------------------------------------------------------

def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision = area under the precision-recall curve.

    Used instead of ROC-AUC because ROC-AUC is dominated by the enormous
    negative class and stays flatteringly high even for weak models.
    """
    return float(average_precision_score(y_true, scores))


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.001) -> dict:
    """Fraction of frauds caught when the threshold is set so that at most
    `target_fpr` of genuine transactions are blocked.

    This is the operations-team question: "if I can afford to annoy 1 in 1000
    good customers, how much fraud do I stop?"
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype="float64")

    negatives = scores[y_true == 0]
    positives = scores[y_true == 1]
    if len(negatives) == 0 or len(positives) == 0:
        return {"threshold": float("nan"), "recall": float("nan"),
                "fpr": float("nan"), "precision": float("nan")}

    # Threshold = the (1 - target_fpr) quantile of the genuine-transaction
    # score distribution. Anything above it gets blocked.
    threshold = float(np.quantile(negatives, 1.0 - target_fpr))

    flagged_pos = int((positives > threshold).sum())
    flagged_neg = int((negatives > threshold).sum())

    recall = flagged_pos / len(positives)
    fpr = flagged_neg / len(negatives)
    precision = flagged_pos / (flagged_pos + flagged_neg) if (flagged_pos + flagged_neg) else 0.0

    return {"threshold": threshold, "recall": float(recall),
            "fpr": float(fpr), "precision": float(precision)}


def bootstrap_pr_auc(
    y_true: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 400,
    seed: int = 7,
) -> tuple[float, float]:
    """95% confidence interval for PR-AUC by resampling the test set.

    This is here for an uncomfortable reason: the honest test set contains only
    about a hundred frauds. A PR-AUC quoted to three decimal places off a
    hundred positives is false precision, and the interval says so out loud.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    n = len(y_true)

    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue  # a resample with no frauds has no PR-AUC
        values.append(average_precision_score(yb, scores[idx]))

    if not values:
        return (float("nan"), float("nan"))
    return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 20
) -> float:
    """Weighted average gap between predicted probability and observed rate.

    Calibration is not decoration here. The cost rule below multiplies a
    predicted probability by a rupee amount. If the model says 0.9 when the
    real rate is 0.3, every expected-loss number downstream is wrong.

    Bins are by quantile rather than equal width, because almost every
    prediction sits near zero and equal-width bins would leave 19 bins empty.
    """
    y_true = np.asarray(y_true, dtype="float64")
    probs = np.asarray(probs, dtype="float64")

    edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return float("nan")

    bin_id = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)

    total = 0.0
    for b in range(len(edges) - 1):
        mask = bin_id == b
        if not mask.any():
            continue
        gap = abs(probs[mask].mean() - y_true[mask].mean())
        total += (mask.sum() / len(probs)) * gap
    return float(total)


def brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(brier_score_loss(y_true, np.clip(probs, 0, 1)))


def reliability_table(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed fraud rate per quantile bin, for the app's plot."""
    y_true = np.asarray(y_true, dtype="float64")
    probs = np.asarray(probs, dtype="float64")

    edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return pd.DataFrame(columns=["bin", "n", "mean_predicted", "observed_rate"])

    bin_id = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = bin_id == b
        if not mask.any():
            continue
        rows.append(
            {
                "bin": b,
                "n": int(mask.sum()),
                "mean_predicted": float(probs[mask].mean()),
                "observed_rate": float(y_true[mask].mean()),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# The cost model -- this is what the slider in the UI drives
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class CostModel:
    """Money, stated explicitly instead of hidden in a threshold.

    fn_cost_is_amount:
        A missed fraud costs the transaction amount (the bank refunds it).
        This is closer to reality than a flat per-case figure, and it means a
        large transaction is worth more caution than a small one.

    fp_cost:
        Blocking a genuine customer costs a fixed amount: a support contact,
        the chance they use another card next time, some goodwill. A flat
        figure is a simplification and is flagged as such in the model card.

    review_capacity_per_1k:
        Optional operational ceiling -- how many transactions per thousand a
        human team can actually review. Any threshold that flags more than
        this is not deployable no matter what it does to expected cost.
    """

    # EUR. The ULB dataset is European card transactions: median amount EUR 22,
    # mean fraud EUR 122. An earlier default of 500 was picked while thinking
    # in rupees, and it quietly broke the whole demo -- blocking one genuine
    # customer priced at six times the average fraud makes "block nobody" the
    # arithmetically correct policy, so the model appeared to save nothing.
    # 25 is roughly a support contact plus some goodwill, which puts the
    # trade-off in the range where a threshold choice actually matters.
    fp_cost: float = 25.0             # cost of blocking one good transaction
    fn_cost_flat: float = 0.0         # extra fixed cost per missed fraud
    fn_cost_is_amount: bool = True    # also lose the transaction amount
    review_capacity_per_1k: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def expected_cost(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost: CostModel,
    sample_weight: np.ndarray | None = None,
) -> dict:
    """Realised cost on a labelled set at one threshold.

    Note this is the *realised* cost using the true labels, not the model's
    own estimate of its cost. Letting a model grade its own homework by
    summing its predicted probabilities is a subtle way of reporting fiction.

    `sample_weight` is how many real transactions each row stands for, and it
    is not optional bookkeeping. The app scores a fraud-enriched sample (every
    fraud plus a slice of genuine rows) so that the demo has something to show.
    That sample runs at roughly 1% fraud against a true rate of 0.17%, so an
    unweighted cost curve overstates fraud six-fold and pushes the recommended
    threshold far too low -- it under-counts the genuine customers each
    sampled genuine row represents. Passing the inverse sampling fraction for
    genuine rows puts the prevalence back.
    """
    y_true = np.asarray(y_true).astype(bool)
    probs = np.asarray(probs, dtype="float64")
    amounts = np.asarray(amounts, dtype="float64")
    w = np.ones_like(probs) if sample_weight is None else np.asarray(sample_weight, dtype="float64")

    flagged = probs >= threshold

    true_pos = flagged & y_true
    false_pos = flagged & ~y_true
    false_neg = ~flagged & y_true

    fraud_loss = float((amounts[false_neg] * w[false_neg]).sum()) if cost.fn_cost_is_amount else 0.0
    fraud_loss += cost.fn_cost_flat * float(w[false_neg].sum())
    friction_loss = cost.fp_cost * float(w[false_pos].sum())

    total_w = float(w.sum())
    return {
        "threshold": float(threshold),
        "tp": int(true_pos.sum()),
        "fp": int(false_pos.sum()),
        "fn": int(false_neg.sum()),
        "tn": int((~flagged & ~y_true).sum()),
        "recall": float(w[true_pos].sum() / max(w[y_true].sum(), 1e-9)),
        "precision": float(w[true_pos].sum() / max(w[flagged].sum(), 1e-9)),
        "flag_rate_per_1k": float(1000 * w[flagged].sum() / max(total_w, 1e-9)),
        "fraud_loss": float(fraud_loss),
        "friction_loss": float(friction_loss),
        "total_cost": float(fraud_loss + friction_loss),
    }


def cost_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    cost: CostModel,
    n_thresholds: int = 200,
    sample_weight: np.ndarray | None = None,
) -> pd.DataFrame:
    """Realised cost across the whole threshold range."""
    probs = np.asarray(probs, dtype="float64")

    # Candidates are drawn from the observed scores themselves. A uniform grid
    # on [0,1] wastes nearly every point in a region no score ever reaches.
    #
    # An earlier version sampled only quantiles 0.90-0.99999, which breaks on a
    # bimodal score distribution: a well-separated model puts almost everything
    # near 0 and a handful near 1, so those quantiles collapse onto a few
    # near-identical values and the recommended threshold stops responding to
    # the cost inputs. Taking evenly-spaced *distinct* scores covers the whole
    # decision space whatever shape the distribution has.
    distinct = np.unique(probs)
    if len(distinct) > n_thresholds:
        idx = np.linspace(0, len(distinct) - 1, n_thresholds).astype(int)
        distinct = distinct[idx]
    candidates = np.unique(np.concatenate([[0.0], distinct, [1.0]]))

    rows = [expected_cost(y_true, probs, amounts, t, cost, sample_weight) for t in candidates]
    return pd.DataFrame(rows)


def pick_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    cost: CostModel,
    sample_weight: np.ndarray | None = None,
) -> dict:
    """Cheapest deployable threshold on a *validation* set.

    Chosen on validation, then applied unchanged to test. Picking the
    threshold on test would be one more way of peeking at the future, and
    would quietly undo the point of the chronological split.
    """
    curve = cost_curve(y_true, probs, amounts, cost, sample_weight=sample_weight)

    if cost.review_capacity_per_1k is not None:
        affordable = curve[curve["flag_rate_per_1k"] <= cost.review_capacity_per_1k]
        if len(affordable):
            curve = affordable

    best = curve.loc[curve["total_cost"].idxmin()]
    return best.to_dict()
