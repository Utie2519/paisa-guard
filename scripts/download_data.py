"""
Download the ULB credit-card fraud dataset.

Why this file exists
--------------------
The brief says: "a data download script. Do not commit large datasets."
creditcard.csv is ~144 MB and 284,807 rows, so it is fetched on demand and
written to data/ (which is gitignored).

Sources, in order of preference
-------------------------------
1. OpenML dataset 42175 ("Credit card fraud detection", the ULB/Worldline set).
   No account needed. This is the default.
2. A local CSV you already downloaded from Kaggle
   (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) -- use --csv.

Usage
-----
    python scripts/download_data.py                 # OpenML
    python scripts/download_data.py --csv ~/Downloads/creditcard.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUT_PARQUET = DATA_DIR / "creditcard.parquet"

# The canonical column layout of the ULB set: Time, V1..V28, Amount, Class.
EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
EXPECTED_ROWS = 284_807


def _from_openml(data_id: int = 42175) -> pd.DataFrame:
    """Fetch the dataset from OpenML as a DataFrame."""
    from sklearn.datasets import fetch_openml

    print(f"[download] fetching OpenML data_id={data_id} (this takes a minute) ...")
    bunch = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
    frame = bunch.frame.copy()

    # OpenML sometimes names the label "Class" and sometimes ships it separately.
    if "Class" not in frame.columns:
        frame["Class"] = bunch.target

    return frame


def _from_csv(path: Path) -> pd.DataFrame:
    print(f"[download] reading local CSV {path} ...")
    return pd.read_csv(path)


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce types and column order, and fail loudly if the file is not the
    dataset we think it is. A silent schema mismatch is the kind of thing that
    produces a beautiful, meaningless results table."""
    frame = frame.rename(columns={c: c.strip() for c in frame.columns})

    missing = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
    if missing:
        raise SystemExit(
            f"[download] FATAL: expected columns are missing: {missing}\n"
            f"           got: {list(frame.columns)[:8]} ..."
        )

    frame = frame[EXPECTED_COLUMNS]

    # Class arrives as a pandas Categorical from OpenML; force it to 0/1 int.
    frame["Class"] = pd.to_numeric(frame["Class"], errors="raise").astype("int8")
    for col in EXPECTED_COLUMNS[:-1]:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float32")

    if len(frame) != EXPECTED_ROWS:
        print(
            f"[download] WARNING: expected {EXPECTED_ROWS:,} rows, got {len(frame):,}. "
            "Continuing, but the published numbers assume the full set."
        )

    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None,
                        help="Path to a creditcard.csv you already downloaded.")
    parser.add_argument("--data-id", type=int, default=42175,
                        help="OpenML data_id (default 42175).")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if data/creditcard.parquet exists.")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUT_PARQUET.exists() and not args.force:
        existing = pd.read_parquet(OUT_PARQUET)
        print(f"[download] {OUT_PARQUET} already exists ({len(existing):,} rows). "
              "Use --force to refetch.")
        return 0

    frame = _from_csv(args.csv) if args.csv else _from_openml(args.data_id)
    frame = _normalise(frame)

    frame.to_parquet(OUT_PARQUET, index=False)
    # Real data: clear the synthetic marker so downstream output stops being
    # stamped as a fixture run.
    marker = DATA_DIR / ".synthetic"
    if marker.exists():
        marker.unlink()
        print("[download] cleared the synthetic-data marker")
    n_fraud = int(frame["Class"].sum())
    print(
        f"[download] wrote {OUT_PARQUET}\n"
        f"           rows={len(frame):,}  frauds={n_fraud:,} "
        f"({100 * n_fraud / len(frame):.3f}%)  "
        f"time span={frame['Time'].max() / 3600:.1f} h"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
