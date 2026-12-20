"""
Loading and splitting. This is the most important file in the repo.

The trap in this problem is a *splitting* trap, so every decision about how
rows are divided lives here, in one place, where it can be audited.

The ULB dataset covers 48 hours of real card transactions. `Time` is seconds
since the first transaction in the file. That gives us a true chronological
order, which means we can split the way a bank actually deploys: fit on the
past, score the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PARQUET = Path(__file__).resolve().parents[1] / "data" / "creditcard.parquet"

SECONDS_PER_DAY = 86_400

# Raw feature columns as they appear in the file.
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", "Amount"] + V_COLUMNS
LABEL = "Class"


@dataclass(frozen=True)
class Split:
    """One train/validation/test division of the data.

    `name` is carried around so that every metric we print can say which
    splitting rule produced it. Mislabelled numbers are how leakage survives
    code review.
    """

    name: str
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for part_name, part in (("train", self.train), ("valid", self.valid), ("test", self.test)):
            rows.append(
                {
                    "split": self.name,
                    "part": part_name,
                    "rows": len(part),
                    "frauds": int(part[LABEL].sum()),
                    "fraud_rate_pct": round(100 * part[LABEL].mean(), 4),
                    "t_start_h": round(part["Time"].min() / 3600, 2),
                    "t_end_h": round(part["Time"].max() / 3600, 2),
                }
            )
        return pd.DataFrame(rows)


def is_synthetic() -> bool:
    """True when data/ holds the generated fixture rather than the real file.

    Checked by train.py, the leakage study, the README injector and the app, so
    that a fixture run is labelled everywhere it could be mistaken for a result.
    """
    return (DATA_PARQUET.parent / ".synthetic").exists()


SYNTHETIC_BANNER = (
    "> ## ⚠️ THESE NUMBERS ARE NOT RESULTS\n"
    "> \n"
    "> This file was generated from the **synthetic fixture** in\n"
    "> `scripts/make_synthetic_fixture.py`, not the real dataset. The fixture\n"
    "> exists so the test suite runs without a 144 MB download. Its numbers say\n"
    "> only that the pipeline executes.\n"
    "> \n"
    "> Regenerate with real data:\n"
    "> \n"
    "> ```bash\n"
    "> python scripts/download_data.py && python scripts/train.py\n"
    "> python scripts/run_leakage_study.py\n"
    "> ```\n"
)


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Read the parquet written by scripts/download_data.py."""
    path = path or DATA_PARQUET
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run:  python scripts/download_data.py"
        )
    frame = pd.read_parquet(path)
    # Sort by Time so that "row order" and "time order" are the same thing
    # everywhere downstream. The file already happens to be sorted, but relying
    # on that is the sort of assumption that quietly breaks.
    return frame.sort_values("Time", kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------
# Duplicate handling
# --------------------------------------------------------------------------

def duplicate_report(frame: pd.DataFrame) -> dict:
    """Exact duplicate rows, ignoring Time.

    Why this matters: the V1..V28 columns are PCA components of the original
    (secret) features. Two rows with identical V1..V28 and identical Amount are
    the same transaction pattern. Under a *random* split, copies of one row can
    land in both train and test -- the model is then scored on rows it has
    already memorised. That is leakage, and on this dataset it is measurable.
    """
    key = V_COLUMNS + ["Amount", LABEL]
    dup_mask = frame.duplicated(subset=key, keep=False)
    dup_rows = frame.loc[dup_mask]
    return {
        "n_rows": len(frame),
        "n_rows_in_a_duplicate_group": int(dup_mask.sum()),
        "n_redundant_copies": int(frame.duplicated(subset=key, keep="first").sum()),
        "n_duplicate_groups": int(dup_rows.groupby(key, observed=True).ngroups) if len(dup_rows) else 0,
        "n_fraud_rows_in_a_duplicate_group": int(dup_rows[LABEL].sum()),
    }


def drop_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the earliest copy of each repeated transaction pattern."""
    key = V_COLUMNS + ["Amount", LABEL]
    return frame.drop_duplicates(subset=key, keep="first").reset_index(drop=True)


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def chronological_split(
    frame: pd.DataFrame,
    train_end_h: float = 16.8,
    valid_end_h: float = 24.0,
) -> Split:
    """The honest split: fit on the past, score the future.

    Defaults put the boundary at the dataset's own day boundary:
      train  = first 16.8 h of day 1
      valid  = rest of day 1            (threshold choice + calibration)
      test   = all of day 2             (never touched until the final table)

    Nothing from `test` influences imputation, scaling, feature choice,
    resampling, calibration or threshold selection.
    """
    t = frame["Time"].to_numpy()
    train_end = train_end_h * 3600
    valid_end = valid_end_h * 3600

    return Split(
        name="chronological",
        train=frame.loc[t < train_end].reset_index(drop=True),
        valid=frame.loc[(t >= train_end) & (t < valid_end)].reset_index(drop=True),
        test=frame.loc[t >= valid_end].reset_index(drop=True),
    )


def random_split(
    frame: pd.DataFrame,
    train_frac: float = 0.7,
    valid_frac: float = 0.1,
    seed: int = 42,
) -> Split:
    """The trap split: shuffle, then cut. Included ONLY so we can measure how
    much it inflates the headline numbers. Never used to pick the shipped model.

    Two things go wrong at once:
      1. Rows from the future end up in training, so the model learns patterns
         it could not have known at scoring time.
      2. Duplicate transaction patterns straddle the train/test boundary.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(frame))
    n_train = int(train_frac * len(frame))
    n_valid = int(valid_frac * len(frame))

    return Split(
        name="random_shuffled",
        train=frame.iloc[order[:n_train]].reset_index(drop=True),
        valid=frame.iloc[order[n_train:n_train + n_valid]].reset_index(drop=True),
        test=frame.iloc[order[n_train + n_valid:]].reset_index(drop=True),
    )


def stratified_random_split(frame: pd.DataFrame, seed: int = 42) -> Split:
    """The trap split that tutorials actually use: random *and* stratified, so
    the fraud rate is identical in every part and the numbers look responsible.
    It leaks exactly as much as `random_split`.
    """
    from sklearn.model_selection import train_test_split

    y = frame[LABEL]
    train, rest = train_test_split(frame, test_size=0.30, random_state=seed, stratify=y)
    valid, test = train_test_split(
        rest, test_size=2 / 3, random_state=seed, stratify=rest[LABEL]
    )
    return Split(
        name="random_stratified",
        train=train.reset_index(drop=True),
        valid=valid.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )
