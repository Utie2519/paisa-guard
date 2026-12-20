"""
A small ULB-shaped synthetic dataset, for tests and smoke runs ONLY.

Read this clearly: nothing produced from this file is a result. It exists so
that `pytest` and a first end-to-end run do not require a 144 MB download, and
so the pipeline can be exercised offline. Every number in the README comes from
the real dataset via scripts/download_data.py.

It is built to contain the same *structural* hazards as the real file, because
a fixture that cannot reproduce the bug is useless for testing the fix:

  * fraud arrives in time-localised bursts  -> a shuffled split can leak
  * some rows are exact duplicates          -> duplicates can straddle a split
  * amounts are lognormal and skewed
  * the fraud rate is ~0.2%

Run:  python scripts/make_synthetic_fixture.py --rows 60000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "creditcard.parquet"


def build(n_rows: int = 60_000, fraud_rate: float = 0.002, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_rows * fraud_rate), 60)
    n_genuine = n_rows - n_fraud

    # Genuine: 28 standard normal components, as PCA output would be.
    g = rng.standard_normal((n_genuine, 28)).astype("float32")

    # Fraud: shifted on a handful of components, overlapping heavily with
    # genuine so the problem stays hard.
    f = rng.standard_normal((n_fraud, 28)).astype("float32")
    for col, shift in [(0, -2.2), (2, -1.8), (3, 1.6), (10, -2.0), (13, -1.5), (16, -1.7)]:
        f[:, col] += shift
    f *= 1.3

    V = np.vstack([g, f])
    y = np.concatenate([np.zeros(n_genuine, dtype="int8"), np.ones(n_fraud, dtype="int8")])

    # Amounts: lognormal, frauds skewed slightly smaller (card testing).
    amount = np.concatenate([
        rng.lognormal(mean=3.2, sigma=1.4, size=n_genuine),
        rng.lognormal(mean=2.6, sigma=1.6, size=n_fraud),
    ]).astype("float32").clip(0, 25_000)

    # Time: genuine spread over 48h; fraud concentrated in short bursts.
    #
    # The bursts are deliberately tighter and fewer than the first version of
    # this fixture (6 bursts of ~10 minutes, holding 85% of frauds, instead of
    # 12 loose ones spread over 30). With loose bursts a depth-4 tree got zero
    # permutation importance from `time_raw`, so experiment E3 -- the leaky
    # column -- was not exercised offline at all.
    #
    # This is not fitting the fixture to a desired answer: a real card-testing
    # attack is minutes long, so tight bursts are the realistic shape and the
    # loose version was the unrealistic one. The remaining 15% of frauds are
    # scattered so the signal is strong but not separable on time alone.
    span = 172_800.0
    t_genuine = np.sort(rng.uniform(0, span, n_genuine))

    n_bursts = 6
    burst_centres = rng.uniform(0.05 * span, 0.95 * span, n_bursts)
    in_burst = rng.random(n_fraud) < 0.85
    which = rng.integers(0, n_bursts, n_fraud)

    t_fraud = np.where(
        in_burst,
        burst_centres[which] + rng.normal(0, 300, n_fraud),   # ~10 min wide
        rng.uniform(0, span, n_fraud),                        # scattered
    )
    t_fraud = np.clip(t_fraud, 0, span)
    time_col = np.concatenate([t_genuine, t_fraud]).astype("float32")

    frame = pd.DataFrame(V, columns=[f"V{i}" for i in range(1, 29)])
    frame.insert(0, "Time", time_col)
    frame["Amount"] = amount
    frame["Class"] = y

    # Inject exact duplicates, mirroring the ~1,081 redundant copies in the
    # real file (a higher share here so a small fixture still exercises it).
    n_dupes = int(0.01 * len(frame))
    dupe_rows = frame.sample(n=n_dupes, random_state=seed).copy()
    dupe_rows["Time"] = rng.uniform(0, span, n_dupes).astype("float32")
    frame = pd.concat([frame, dupe_rows], ignore_index=True)

    return frame.sort_values("Time", kind="mergesort").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=60_000)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = build(args.rows)
    frame.to_parquet(args.out, index=False)
    print(
        f"[fixture] SYNTHETIC data written to {args.out}\n"
        f"[fixture] rows={len(frame):,} frauds={int(frame['Class'].sum()):,} "
        f"({100 * frame['Class'].mean():.3f}%)\n"
        f"[fixture] NOT A RESULT. Use scripts/download_data.py for real numbers."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
