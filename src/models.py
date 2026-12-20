"""
Models: two honest baselines, one unsupervised baseline, one gradient-boosted
tree, and the calibration layer that makes their scores usable as money.

Everything is wrapped in a scikit-learn Pipeline so that any preprocessing
(scaling in particular) is fitted inside `fit` on training rows only. This is
not stylistic. Fitting a StandardScaler on the full dataset before splitting is
one of the four leaks measured in reports/leakage.md, and a Pipeline makes that
mistake structurally hard to commit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Baseline 1: a rule, not a model
# --------------------------------------------------------------------------

class AmountRule(BaseEstimator, ClassifierMixin):
    """Flag anything above an amount threshold.

    This is the baseline that matters most, because it is roughly what a bank
    does with no model at all. If a gradient-boosted ensemble cannot beat
    "block big transactions", the ensemble is not worth deploying.

    The threshold is fitted, not guessed: it is the amount quantile that
    minimises validation cost. Hard-coding "EUR 200" and calling it a baseline
    would be setting up a straw man.
    """

    def __init__(self, quantile: float = 0.999):
        self.quantile = quantile

    def fit(self, X, y=None):
        amounts = np.asarray(X["amount"], dtype="float64")
        self.threshold_ = float(np.quantile(amounts, self.quantile))
        # Sorted training amounts, used as the empirical CDF at score time.
        self.amount_ecdf_ = np.sort(amounts)
        self.classes_ = np.array([0, 1])

        # Fit the *direction* too. "Block big transactions" is the intuitive
        # rule, but on card data the opposite is often true -- card-testing
        # fraud uses small amounts to check whether a stolen card is live.
        # A baseline that is wrong about its own direction is a straw man, and
        # beating a straw man proves nothing. So the direction is learned from
        # labels, same as any other fitted parameter.
        self.high_is_risky_ = True
        if y is not None and np.sum(y) > 0:
            y = np.asarray(y).astype(bool)
            self.high_is_risky_ = bool(amounts[y].mean() >= amounts[~y].mean())
        return self

    def predict_proba(self, X):
        amounts = np.asarray(X["amount"], dtype="float64")

        # A rule has no notion of probability. We emit the amount's percentile
        # position within the training distribution, flipped if small amounts
        # are the risky ones. Using the empirical CDF rather than a squashed
        # raw difference matters: a logistic of (amount - threshold) saturates
        # for almost every row, collapsing the ranking into near-ties and
        # making the baseline look worse than the rule actually is.
        #
        # This column is a ranking, not a probability. The model card says so,
        # and it must not be fed to the cost model as one without calibration.
        pos = np.searchsorted(self.amount_ecdf_, amounts, side="right") / len(self.amount_ecdf_)
        score = pos if getattr(self, "high_is_risky_", True) else 1.0 - pos
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------
# Baseline 2: unsupervised anomaly detection
# --------------------------------------------------------------------------

class IsolationForestScorer(BaseEstimator, ClassifierMixin):
    """Isolation Forest, wrapped to look like a classifier.

    Included because "fraud is rare, so use anomaly detection" is the most
    common suggestion in this problem space, and it is worth showing with
    numbers that an unsupervised detector given no labels does far worse than
    a supervised model given a few hundred.
    """

    def __init__(self, n_estimators: int = 200, contamination: float = 0.002):
        self.n_estimators = n_estimators
        self.contamination = contamination

    def fit(self, X, y=None):
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ).fit(X)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        # score_samples: lower = more anomalous. Flip and squash to [0,1].
        raw = -self.model_.score_samples(X)
        lo, hi = raw.min(), raw.max()
        score = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------
# Model builders
# --------------------------------------------------------------------------

def build_logistic(class_weight: str | None = "balanced") -> Pipeline:
    """Linear baseline. Scaler is inside the pipeline on purpose."""
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "clf",
                # No n_jobs: scikit-learn removed it from LogisticRegression
                # (it only ever applied to the ovr multinomial path, which is
                # gone). Passing it raises TypeError on >=1.10.
                LogisticRegression(
                    max_iter=2000,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def build_gbdt(class_weight: str | None = "balanced") -> Pipeline:
    """The candidate model.

    HistGradientBoostingClassifier rather than XGBoost/LightGBM: it ships with
    scikit-learn, so the deployed app needs no extra wheel on a free tier, and
    it trains this dataset on two CPU cores in a few seconds.

    Hyperparameters are deliberately modest. With ~350 frauds in the training
    slice, a deep high-capacity ensemble memorises them. Depth and leaf count
    are held down and early stopping watches a time-ordered validation slice.
    """
    return Pipeline(
        [
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=4,
                    max_leaf_nodes=15,
                    learning_rate=0.06,
                    max_iter=400,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=25,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


MODEL_REGISTRY = {
    "rule_amount": lambda: AmountRule(),
    "isolation_forest": lambda: IsolationForestScorer(),
    "logistic": lambda: build_logistic(),
    "gbdt": lambda: build_gbdt(),
}


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------

def calibrate(model, X_valid: pd.DataFrame, y_valid: np.ndarray, method: str | None = None):
    """Wrap a fitted model so predict_proba returns something meaningful.

    Method choice is driven by how many positives validation actually has:

      * isotonic is more flexible but needs data. With a few dozen positives it
        happily produces a step function that fits noise.
      * sigmoid (Platt) fits two parameters and degrades gracefully.

    Threshold of 150 positives is a judgement call, recorded here rather than
    buried, and the chosen method is printed in the results table.
    """
    n_pos = int(np.sum(y_valid))
    if method is None:
        method = "isotonic" if n_pos >= 150 else "sigmoid"

    # scikit-learn moved the goalposts here. Up to 1.5 you passed
    # cv="prefit"; from 1.6 that is gone and you wrap the fitted estimator in
    # FrozenEstimator instead. Both paths are supported so the repo installs
    # on whatever the free host resolves.
    # With a FrozenEstimator the wrapped model is not refitted, but
    # CalibratedClassifierCV still runs its internal CV to fit one calibrator
    # per fold and average them. With very few positives that is degenerate
    # (sklearn warns "the least populated class has only 4 members"), so the
    # fold count is derived from the positive count rather than left at 5.
    n_folds = int(min(5, max(2, n_pos // 10)))

    try:
        from sklearn.frozen import FrozenEstimator

        calibrated = CalibratedClassifierCV(
            FrozenEstimator(model), method=method, cv=n_folds
        )
    except ImportError:  # scikit-learn < 1.6
        calibrated = CalibratedClassifierCV(model, method=method, cv="prefit")

    calibrated.fit(X_valid, y_valid)
    calibrated.calibration_method_used_ = method
    calibrated.calibration_folds_used_ = n_folds
    return calibrated


# --------------------------------------------------------------------------
# Reason codes
# --------------------------------------------------------------------------

def reason_codes(
    model,
    row: pd.DataFrame,
    baseline_row: pd.Series,
    top_k: int = 3,
) -> list[dict]:
    """Why did this transaction score as it did?

    Method: single-feature occlusion. For each feature, replace that one value
    with the training-set median and re-score. The drop in predicted
    probability is that feature's contribution.

    This is not SHAP, and the difference is worth stating in an interview:

      * SHAP averages over coalitions of features and satisfies additivity.
        Occlusion changes one feature at a time against a single reference, so
        it understates features that only matter jointly, and the
        contributions do not sum to the prediction.
      * In exchange it needs no extra dependency, it is exact rather than
        sampled, it costs one batched predict call, and every step of it can
        be explained without hand-waving.

    For a demo whose job is to show *a* reason to a fraud analyst, that trade
    is defensible. For a regulatory adverse-action notice it would not be, and
    the model card says so.
    """
    assert len(row) == 1, "reason_codes expects exactly one row"

    features = list(row.columns)
    base_score = float(model.predict_proba(row)[:, 1][0])

    # Build one matrix with a perturbed copy per feature, then a single predict.
    perturbed = pd.concat([row] * len(features), ignore_index=True)
    for i, col in enumerate(features):
        perturbed.loc[i, col] = baseline_row[col]

    scores = model.predict_proba(perturbed)[:, 1]
    contributions = base_score - scores  # positive = this feature pushed risk up

    order = np.argsort(-np.abs(contributions))[:top_k]
    return [
        {
            "feature": features[i],
            "value": float(row.iloc[0][features[i]]),
            "contribution": float(contributions[i]),
            "direction": "raises risk" if contributions[i] > 0 else "lowers risk",
        }
        for i in order
    ]
