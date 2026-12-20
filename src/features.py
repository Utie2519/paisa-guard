"""
Feature construction, split into an honest set and a leaky set.

The second half of the trap is a *feature* trap: a column that is present in
the file but would not be available, or would not mean the same thing, at
scoring time.

In this dataset that column is `Time`.

  * `Time` is "seconds since the first transaction in this file". It is an
    index into one particular 48-hour export. A model given raw `Time` can
    learn "frauds cluster around second 40,000-ish" and score well on a random
    split of the same file. Deployed tomorrow, that number means nothing --
    there is no second 40,000 of tomorrow.

  * Time *of day*, derived from the same column, is a real and usable signal:
    you always know the local clock time of a transaction. Caveat recorded in
    the model card: the dataset does not say what wall-clock time t=0 was, so
    "hour" here is hours-since-start-of-day-1, not hours-since-midnight. The
    cyclical shape is real; the labelling of the phase is not.

The PaySim variant of this problem has a louder version of the same trap --
`newbalanceOrig` is literally `oldbalanceOrg - amount` for exactly the
transaction types the fraud agent uses, so the balance columns reconstruct the
label. We are on the ULB set, so the leak here is temporal rather than
arithmetic, and we measure it instead of asserting it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LABEL, SECONDS_PER_DAY, V_COLUMNS

# Features that are genuinely knowable when a transaction arrives.
HONEST_FEATURES = V_COLUMNS + [
    "amount",
    "log_amount",
    "amount_is_round",
    "hour_sin",
    "hour_cos",
    "is_night",
]

# Same as above plus the one column that should not be there.
LEAKY_FEATURES = HONEST_FEATURES + ["time_raw"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive model inputs from the raw columns.

    Deliberately stateless: every value for a row is computed from that row
    alone. No group means, no target encoding, no 'rolling 24h count for this
    card' -- the dataset has no card identifier, so any such feature would have
    to be faked. Statelessness also means this function cannot leak across the
    train/test boundary even if someone calls it on the full frame.
    """
    out = pd.DataFrame(index=frame.index)

    for col in V_COLUMNS:
        out[col] = frame[col].astype("float32")

    amount = frame["Amount"].astype("float64")
    out["amount"] = amount.astype("float32")
    # Amounts are heavily right-skewed (median ~EUR 22, max ~EUR 25,691).
    out["log_amount"] = np.log1p(amount).astype("float32")
    # Round amounts are a weak but real signal in card testing.
    out["amount_is_round"] = (np.isclose(amount % 100, 0) & (amount > 0)).astype("float32")

    seconds_into_day = frame["Time"].astype("float64") % SECONDS_PER_DAY
    hour = seconds_into_day / 3600.0
    # Encode the clock as a circle so hour 23.9 and hour 0.1 are neighbours.
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0).astype("float32")
    out["is_night"] = ((hour < 6) | (hour >= 22)).astype("float32")

    # The leaky one. Built here so the leakage experiment can switch it on,
    # but excluded from HONEST_FEATURES so it can never reach the shipped model
    # by accident.
    out["time_raw"] = frame["Time"].astype("float32")

    return out


def xy(frame: pd.DataFrame, feature_set: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (X, y) for a frame, restricted to the named feature set."""
    features = build_features(frame)
    missing = [c for c in feature_set if c not in features.columns]
    if missing:
        raise KeyError(f"unknown features requested: {missing}")
    return features[feature_set], frame[LABEL].to_numpy().astype("int8")


def human_readable(name: str) -> str:
    """Feature names a non-engineer can read, for the reason codes in the UI."""
    mapping = {
        "amount": "Transaction amount",
        "log_amount": "Transaction amount (log scale)",
        "amount_is_round": "Round-number amount",
        "hour_sin": "Time of day",
        "hour_cos": "Time of day",
        "is_night": "Night-time transaction",
        "time_raw": "Seconds since dataset start (LEAKY)",
    }
    if name in mapping:
        return mapping[name]
    if name.startswith("V"):
        # V1..V28 are anonymised PCA components. Pretending to name them
        # ("merchant risk", "velocity") would be a lie, so we don't.
        return f"Anonymised pattern {name}"
    return name
