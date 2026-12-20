"""
Tests that guard the fix, not the feature.

Most of this repo's value is in *not* leaking, so that is what is tested. Each
test corresponds to one of the mistakes measured in reports/leakage.md, and
would fail if someone "simplified" the pipeline back into the trap.

Run:  pytest -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_synthetic_fixture import build  # noqa: E402
from src import data as D  # noqa: E402
from src import features as F  # noqa: E402
from src import metrics as M  # noqa: E402


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return build(n_rows=8_000, seed=1)


# --------------------------------------------------------------------------
# E1: the chronological split must not overlap in time
# --------------------------------------------------------------------------

def test_chronological_split_has_no_time_overlap(frame):
    split = D.chronological_split(D.drop_duplicates(frame))
    assert split.train["Time"].max() <= split.valid["Time"].min()
    assert split.valid["Time"].max() <= split.test["Time"].min()


def test_random_split_does_overlap_in_time(frame):
    """Documents the hazard rather than asserting it away: a shuffled split
    genuinely does put future rows in train, which is the point of E1."""
    split = D.stratified_random_split(D.drop_duplicates(frame))
    assert split.train["Time"].max() > split.test["Time"].min()


# --------------------------------------------------------------------------
# E2: de-duplication must actually de-duplicate
# --------------------------------------------------------------------------

def test_fixture_contains_duplicates(frame):
    assert D.duplicate_report(frame)["n_redundant_copies"] > 0


def test_dedup_removes_all_redundant_copies(frame):
    assert D.duplicate_report(D.drop_duplicates(frame))["n_redundant_copies"] == 0


def test_no_duplicate_pattern_spans_train_and_test(frame):
    """The specific failure E2 measures: the same transaction pattern present
    on both sides of the boundary."""
    split = D.chronological_split(D.drop_duplicates(frame))
    key = D.V_COLUMNS + ["Amount"]
    train_keys = set(map(tuple, split.train[key].round(6).to_numpy()))
    test_keys = set(map(tuple, split.test[key].round(6).to_numpy()))
    assert not (train_keys & test_keys)


# --------------------------------------------------------------------------
# E3: the leaky column must not be reachable from the honest feature set
# --------------------------------------------------------------------------

def test_honest_features_exclude_raw_time():
    assert "time_raw" not in F.HONEST_FEATURES
    assert "Time" not in F.HONEST_FEATURES


def test_leaky_set_is_the_honest_set_plus_exactly_one_column():
    assert set(F.LEAKY_FEATURES) - set(F.HONEST_FEATURES) == {"time_raw"}


def test_features_are_row_independent(frame):
    """Statelessness: a row's features must not depend on which other rows it
    was computed alongside. If this ever fails, some group statistic has crept
    in and the train/test boundary is no longer airtight."""
    batch = F.build_features(frame)
    alone = F.build_features(frame.iloc[[17]])
    pd.testing.assert_frame_equal(
        batch.iloc[[17]].reset_index(drop=True),
        alone.reset_index(drop=True),
    )


# --------------------------------------------------------------------------
# E5: preprocessing must live inside the model, not outside it
# --------------------------------------------------------------------------

def test_model_carries_its_own_scaler():
    """A bare LogisticRegression with an externally fitted scaler is how E5
    happens. The builder must return a Pipeline that owns its scaler."""
    from sklearn.pipeline import Pipeline

    from src import models as Mod

    model = Mod.build_logistic()
    assert isinstance(model, Pipeline)
    assert "scale" in dict(model.named_steps)


# --------------------------------------------------------------------------
# The cost model: arithmetic checked by hand
# --------------------------------------------------------------------------

def test_expected_cost_matches_hand_calculation():
    #              row:    0      1      2      3
    y = np.array([1, 0, 1, 0])
    probs = np.array([0.9, 0.8, 0.1, 0.2])
    amounts = np.array([1000.0, 50.0, 400.0, 70.0])
    cost = M.CostModel(fp_cost=500.0, fn_cost_is_amount=True, fn_cost_flat=0.0)

    out = M.expected_cost(y, probs, amounts, threshold=0.5, cost=cost)

    # Flagged: rows 0 and 1.  Row 0 is fraud -> caught. Row 1 is genuine -> FP.
    # Not flagged: rows 2 and 3. Row 2 is fraud -> missed, costs its 400.
    assert out["tp"] == 1 and out["fp"] == 1 and out["fn"] == 1 and out["tn"] == 1
    assert out["fraud_loss"] == pytest.approx(400.0)
    assert out["friction_loss"] == pytest.approx(500.0)
    assert out["total_cost"] == pytest.approx(900.0)
    assert out["recall"] == pytest.approx(0.5)
    assert out["precision"] == pytest.approx(0.5)


def test_threshold_is_chosen_without_seeing_test():
    """pick_threshold takes only the arrays it is handed. This test exists so
    that a future refactor passing test arrays in here is an obvious diff."""
    import inspect

    params = list(inspect.signature(M.pick_threshold).parameters)
    assert params[:4] == ["y_true", "probs", "amounts", "cost"]
    # sample_weight is permitted; anything named like a test split is not.
    assert not any("test" in name for name in params)


def test_recall_at_fpr_respects_its_budget():
    rng = np.random.default_rng(0)
    y = np.concatenate([np.zeros(10_000, dtype=int), np.ones(100, dtype=int)])
    scores = np.concatenate([rng.beta(2, 20, 10_000), rng.beta(8, 4, 100)])

    out = M.recall_at_fpr(y, scores, target_fpr=0.001)
    assert out["fpr"] <= 0.001 + 1e-9
    assert 0.0 <= out["recall"] <= 1.0
