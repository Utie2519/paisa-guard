"""
The trap, measured.

The brief for A3 says: "A random split lets the model peek at the future, and
some columns give away the label. Use a time-based split and explain which
columns leak and why."

Describing a leak is cheap. This script puts a number on four separate ones,
holding the model and the feature set fixed so each number is attributable to
exactly one mistake.

    E0  honest            chronological split, honest features, de-duplicated
    E1  random_split      the same everything, shuffled split instead
    E2  duplicates_kept   random split with duplicate rows left in
    E3  leaky_time_col    chronological split, raw `Time` added as a feature
    E4  smote_before      SMOTE applied before splitting (the classic)
    E5  scaler_before     StandardScaler fitted on all rows before splitting

Output: reports/leakage.csv and reports/leakage.md

Run:  python scripts/run_leakage_study.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data as D          # noqa: E402
from src import features as F      # noqa: E402
from src import metrics as M       # noqa: E402
from src import models as Mod      # noqa: E402

REPORTS = ROOT / "reports"
TARGET_FPR = 0.001  # block at most 1 in 1000 genuine transactions


def _fit_and_score(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    feature_set: list[str],
    *,
    pre_split_scaled: bool = False,
    pre_fitted_scaler=None,
) -> dict:
    """Fit the candidate model and return test-set metrics.

    `pre_split_scaled` exists only to reproduce experiment E5: the features
    arriving here have already been transformed by a scaler fitted on the full
    dataset, so the in-pipeline scaler is skipped to avoid scaling twice.
    """
    X_tr, y_tr = F.xy(train, feature_set) if not pre_split_scaled else (train[feature_set], train[D.LABEL].to_numpy())
    X_va, y_va = F.xy(valid, feature_set) if not pre_split_scaled else (valid[feature_set], valid[D.LABEL].to_numpy())
    X_te, y_te = F.xy(test, feature_set) if not pre_split_scaled else (test[feature_set], test[D.LABEL].to_numpy())

    model = Mod.build_gbdt()
    model.fit(X_tr, y_tr)

    # Calibrate on validation so the probabilities mean something; the metrics
    # below (PR-AUC, recall@FPR) are rank-based and unaffected, but the shipped
    # model needs this and we want the experiment to mirror the real pipeline.
    calibrated = Mod.calibrate(model, X_va, y_va)
    probs = calibrated.predict_proba(X_te)[:, 1]

    at_fpr = M.recall_at_fpr(y_te, probs, TARGET_FPR)
    lo, hi = M.bootstrap_pr_auc(y_te, probs)

    from sklearn.metrics import roc_auc_score

    return {
        "test_rows": len(y_te),
        "test_frauds": int(y_te.sum()),
        "pr_auc": M.pr_auc(y_te, probs),
        "pr_auc_lo95": lo,
        "pr_auc_hi95": hi,
        "roc_auc": float(roc_auc_score(y_te, probs)),
        f"recall_at_fpr_{TARGET_FPR}": at_fpr["recall"],
        "precision_at_that_point": at_fpr["precision"],
        "ece": M.expected_calibration_error(y_te, probs),
    }


def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    raw = D.load_raw()

    dup = D.duplicate_report(raw)
    print("[leakage] duplicate report:")
    for k, v in dup.items():
        print(f"           {k:>36}: {v:,}")

    deduped = D.drop_duplicates(raw)
    print(f"[leakage] de-duplicated: {len(raw):,} -> {len(deduped):,} rows")

    results: list[dict] = []

    def record(exp_id: str, label: str, note: str, payload: dict) -> None:
        results.append({"experiment": exp_id, "setup": label, "what_is_wrong": note, **payload})
        print(f"[leakage] {exp_id} {label:<22} PR-AUC={payload['pr_auc']:.4f}  "
              f"recall@{TARGET_FPR:.1%}FPR={payload[f'recall_at_fpr_{TARGET_FPR}']:.3f}")

    t0 = time.time()

    # ---------------- E0: the honest reference ----------------
    split = D.chronological_split(deduped)
    print("\n[leakage] chronological split shape:")
    print(split.summary().to_string(index=False))
    record("E0", "honest", "nothing (reference)",
           _fit_and_score(split.train, split.valid, split.test, F.HONEST_FEATURES))

    # ---------------- E1: shuffled split ----------------
    # Same model, same features, same de-duplicated data. The ONLY change is
    # that rows are shuffled before cutting, so training sees the future.
    rsplit = D.stratified_random_split(deduped)
    record("E1", "random_split", "train contains rows from after the test period",
           _fit_and_score(rsplit.train, rsplit.valid, rsplit.test, F.HONEST_FEATURES))

    # ---------------- E2: shuffled split, duplicates kept ----------------
    # Now add the duplicates back. Copies of the same transaction pattern can
    # land on both sides of the boundary, so part of the test set is memorised.
    rsplit_dup = D.stratified_random_split(raw)
    record("E2", "duplicates_kept", "identical rows in both train and test",
           _fit_and_score(rsplit_dup.train, rsplit_dup.valid, rsplit_dup.test, F.HONEST_FEATURES))

    # ---------------- E3: the leaky column ----------------
    # Back to the honest split; the only change is that raw `Time` is a feature.
    record("E3", "leaky_time_col", "raw Time indexes this 48h file, not the clock",
           _fit_and_score(split.train, split.valid, split.test, F.LEAKY_FEATURES))

    # ---------------- E4: SMOTE before the split ----------------
    # The single most common error in fraud notebooks. Synthetic minority rows
    # are interpolated between neighbours across the whole dataset, so the test
    # set ends up holding rows manufactured from training rows.
    try:
        from imblearn.over_sampling import SMOTE

        X_all = F.build_features(deduped)[F.HONEST_FEATURES]
        y_all = deduped[D.LABEL].to_numpy()
        X_res, y_res = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_all, y_all)

        resampled = X_res.copy()
        resampled[D.LABEL] = y_res
        # SMOTE drops Time; re-attach a placeholder so the split helpers work.
        resampled["Time"] = 0.0
        resampled["Amount"] = np.expm1(resampled["log_amount"]).clip(lower=0)

        srsplit = D.stratified_random_split(resampled)
        record("E4", "smote_before_split",
               "test rows were synthesised from training rows",
               _fit_and_score(srsplit.train, srsplit.valid, srsplit.test,
                              F.HONEST_FEATURES, pre_split_scaled=True))
    except ImportError:
        print("[leakage] E4 skipped: pip install -r requirements-dev.txt for imbalanced-learn")

    # ---------------- E5: scaler fitted before the split ----------------
    # Milder, and the one people defend as harmless. The test set's mean and
    # variance inform the transform applied to training data.
    from sklearn.preprocessing import StandardScaler

    all_features = F.build_features(deduped)[F.HONEST_FEATURES]
    scaler = StandardScaler().fit(all_features)  # <-- fitted on everything
    scaled = pd.DataFrame(scaler.transform(all_features), columns=F.HONEST_FEATURES)
    scaled[D.LABEL] = deduped[D.LABEL].to_numpy()
    scaled["Time"] = deduped["Time"].to_numpy()

    s_split = D.chronological_split(scaled)
    record("E5", "scaler_before_split", "scaler saw test-set statistics",
           _fit_and_score(s_split.train, s_split.valid, s_split.test,
                          F.HONEST_FEATURES, pre_split_scaled=True))

    # ---------------- write it out ----------------
    frame = pd.DataFrame(results)
    frame.to_csv(REPORTS / "leakage.csv", index=False)

    honest_pr = frame.loc[frame.experiment == "E0", "pr_auc"].iloc[0]
    frame["pr_auc_inflation_vs_honest"] = (frame["pr_auc"] - honest_pr).round(4)

    _write_markdown(frame, dup, honest_pr, time.time() - t0)
    print(f"\n[leakage] done in {time.time() - t0:.0f}s -> reports/leakage.md")
    return 0


def _write_markdown(frame: pd.DataFrame, dup: dict, honest_pr: float, elapsed: float) -> None:
    rc = f"recall_at_fpr_{TARGET_FPR}"
    lines = [
        "# The trap, measured",
        "",
        "Every row below uses the **same model** (`HistGradientBoostingClassifier`,",
        "identical hyperparameters) and the **same feature set**, except where the",
        "'what is wrong' column says otherwise. So each gap is attributable to one",
        "mistake rather than to a pile of differences.",
        "",
        "`E0` is the honest reference: chronological split, de-duplicated, no raw",
        "`Time`, all preprocessing fitted inside the training fold.",
        "",
        "| # | Setup | What is wrong | PR-AUC | 95% CI | Recall @0.1% FPR | ROC-AUC | Inflation vs honest |",
        "|---|-------|---------------|--------|--------|------------------|---------|---------------------|",
    ]
    for _, r in frame.iterrows():
        lines.append(
            f"| {r['experiment']} | `{r['setup']}` | {r['what_is_wrong']} | "
            f"**{r['pr_auc']:.4f}** | {r['pr_auc_lo95']:.3f}–{r['pr_auc_hi95']:.3f} | "
            f"{r[rc]:.3f} | {r['roc_auc']:.4f} | "
            f"{r['pr_auc_inflation_vs_honest']:+.4f} |"
        )

    lines += [
        "",
        "## Duplicate rows in this dataset",
        "",
        "Two rows with identical `V1..V28` and `Amount` are the same transaction",
        "pattern (the V columns are PCA components of the original features).",
        "",
        "| Quantity | Count |",
        "|----------|-------|",
    ]
    for k, v in dup.items():
        lines.append(f"| {k.replace('_', ' ')} | {v:,} |")

    lines += [
        "",
        "## Why each one is wrong",
        "",
        "**E1 — shuffled split.** Card fraud arrives in bursts: one compromised",
        "merchant or one card-testing script produces a cluster of similar",
        "transactions within minutes. Shuffle, and half of a burst trains the model",
        "while the other half tests it. The model is being asked to recognise an",
        "attack it has already seen, which is not the job. In production you fit on",
        "what happened up to today and score tomorrow, so that is how it is scored",
        "here.",
        "",
        "**E2 — duplicates across the boundary.** On top of E1, exact copies of a row",
        "appear in train and test. That part of the test score is pure recall of",
        "memorised rows. De-duplicating is not optional cleanup; leaving duplicates",
        "in while shuffling inflates the headline directly.",
        "",
        "**E3 — the leaky column.** `Time` is seconds since the first transaction in",
        "*this file*. It is a row index wearing a unit. Given it, the model can learn",
        "'risk is elevated around second 40,000' and look good on a random split of",
        "the same file. Deployed, there is no second 40,000 of next Tuesday. Time",
        "*of day*, derived from the same column, is legitimate and is kept — the",
        "difference is whether the value would still mean the same thing tomorrow.",
        "",
        "**E4 — resampling before splitting.** SMOTE manufactures minority rows by",
        "interpolating between near neighbours. Do it before the split and test rows",
        "are built out of training rows. The resulting score measures the model's",
        "ability to recognise its own training data wearing a hat. Resampling, if",
        "used at all, belongs strictly inside the training fold.",
        "",
        "**E5 — preprocessing before splitting.** The mildest of the four and the one",
        "people argue about. A `StandardScaler` fitted on all rows encodes the test",
        "set's mean and variance into the transform applied to training rows. The",
        "effect is small here, which is exactly why it survives review — but 'small",
        "and undisclosed' is still the wrong column in an honest table.",
        "",
        "## What this means for the headline number",
        "",
        f"The honest PR-AUC is **{honest_pr:.4f}**. Published fraud-detection results",
        "on this dataset routinely quote figures well above that. The gap is not",
        "because those models are better.",
        "",
        f"_Generated by `scripts/run_leakage_study.py` in {elapsed:.0f}s._",
    ]
    (REPORTS / "leakage.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
