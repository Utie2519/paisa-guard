"""
Train the shipped model and write the honest evaluation table.

Order of operations, which is the whole point:

  1. de-duplicate
  2. split chronologically          <- test is day 2 and is not touched again
  3. fit each model on train only
  4. calibrate on validation
  5. choose the decision threshold on validation, using the cost model
  6. ONCE, at the end, score test

Run:  python scripts/train.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data as D          # noqa: E402
from src import features as F      # noqa: E402
from src import metrics as M       # noqa: E402
from src import models as Mod      # noqa: E402

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
TARGET_FPR = 0.001
SHIPPED = "gbdt"


def main() -> int:
    ARTIFACTS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    t0 = time.time()

    raw = D.load_raw()
    dup = D.duplicate_report(raw)
    frame = D.drop_duplicates(raw)
    split = D.chronological_split(frame)

    print("[train] split:")
    print(split.summary().to_string(index=False))
    if split.test[D.LABEL].sum() < 30:
        print("[train] WARNING: fewer than 30 frauds in test. Every interval will be wide.")

    X_tr, y_tr = F.xy(split.train, F.HONEST_FEATURES)
    X_va, y_va = F.xy(split.valid, F.HONEST_FEATURES)
    X_te, y_te = F.xy(split.test, F.HONEST_FEATURES)

    amt_va = split.valid["Amount"].to_numpy(dtype="float64")
    amt_te = split.test["Amount"].to_numpy(dtype="float64")

    # The cost model used to pick the shipped threshold. The app lets the user
    # move it; this is only the default shown on load.
    cost = M.CostModel(fp_cost=500.0, fn_cost_is_amount=True, review_capacity_per_1k=None)

    rows = []
    fitted = {}

    for name, builder in Mod.MODEL_REGISTRY.items():
        print(f"\n[train] fitting {name} ...")
        t = time.time()
        model = builder()
        model.fit(X_tr, y_tr)

        # The amount rule and isolation forest emit pseudo-scores, not
        # probabilities. Calibrating them makes the comparison fair: every
        # model is judged on a calibrated probability, so nobody is penalised
        # for having an oddly-scaled raw score.
        calibrated = Mod.calibrate(model, X_va, y_va)
        method = getattr(calibrated, "calibration_method_used_", "n/a")

        p_va = calibrated.predict_proba(X_va)[:, 1]
        p_te = calibrated.predict_proba(X_te)[:, 1]

        # Threshold chosen on validation, then frozen.
        chosen = M.pick_threshold(y_va, p_va, amt_va, cost)
        at_test = M.expected_cost(y_te, p_te, amt_te, chosen["threshold"], cost)

        at_fpr = M.recall_at_fpr(y_te, p_te, TARGET_FPR)
        lo, hi = M.bootstrap_pr_auc(y_te, p_te)

        rows.append(
            {
                "model": name,
                "is_baseline": name != SHIPPED,
                "calibration": method,
                "pr_auc": M.pr_auc(y_te, p_te),
                "pr_auc_lo95": lo,
                "pr_auc_hi95": hi,
                "roc_auc": float(roc_auc_score(y_te, p_te)),
                "recall_at_0.1pct_fpr": at_fpr["recall"],
                "precision_at_0.1pct_fpr": at_fpr["precision"],
                "ece": M.expected_calibration_error(y_te, p_te),
                "brier": M.brier(y_te, p_te),
                "threshold_from_valid": chosen["threshold"],
                "test_recall_at_threshold": at_test["recall"],
                "test_precision_at_threshold": at_test["precision"],
                "test_flag_rate_per_1k": at_test["flag_rate_per_1k"],
                "test_total_cost": at_test["total_cost"],
                "fit_seconds": round(time.time() - t, 1),
            }
        )
        fitted[name] = calibrated
        print(f"[train]   PR-AUC={rows[-1]['pr_auc']:.4f}  "
              f"recall@0.1%FPR={at_fpr['recall']:.3f}  "
              f"cost={at_test['total_cost']:,.0f}  ({rows[-1]['fit_seconds']}s)")

    results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    results.to_csv(REPORTS / "results.csv", index=False)

    # ---------------- what the app needs at runtime ----------------
    shipped = fitted[SHIPPED]
    shipped_row = results.loc[results.model == SHIPPED].iloc[0]

    # "Do nothing" cost floor: refund every fraud, block nobody. The model has
    # to beat this to be worth deploying at all.
    do_nothing = float(amt_te[y_te.astype(bool)].sum())
    # "Block everything" ceiling, for completeness.
    block_all = float(cost.fp_cost * (len(y_te) - y_te.sum()))

    metadata = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "synthetic_fixture": D.is_synthetic(),
        "shipped_model": SHIPPED,
        "feature_set": F.HONEST_FEATURES,
        "threshold": float(shipped_row["threshold_from_valid"]),
        "cost_model_default": cost.as_dict(),
        "split": split.summary().to_dict(orient="records"),
        "duplicate_report": dup,
        "headline": {
            "pr_auc": float(shipped_row["pr_auc"]),
            "pr_auc_ci": [float(shipped_row["pr_auc_lo95"]), float(shipped_row["pr_auc_hi95"])],
            "recall_at_0.1pct_fpr": float(shipped_row["recall_at_0.1pct_fpr"]),
            "ece": float(shipped_row["ece"]),
        },
        "cost_reference": {
            "do_nothing_refund_all_fraud": do_nothing,
            "block_every_transaction": block_all,
            "model_at_chosen_threshold": float(shipped_row["test_total_cost"]),
        },
        # Reference row for occlusion-based reason codes: the training median.
        "train_medians": X_tr.median().to_dict(),
        # Reference distribution for the drift panel.
        "drift_reference": {
            col: {
                "mean": float(X_tr[col].mean()),
                "std": float(X_tr[col].std()),
                "q10": float(X_tr[col].quantile(0.10)),
                "q50": float(X_tr[col].quantile(0.50)),
                "q90": float(X_tr[col].quantile(0.90)),
            }
            for col in F.HONEST_FEATURES
        },
    }

    joblib.dump(shipped, ARTIFACTS / "model.joblib", compress=3)
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    # A small, committed sample so the app can run its simulator without the
    # 144 MB file. Stratified to keep enough frauds to be interesting.
    sample, genuine_weight = _demo_sample(split.test, n_genuine=4000)
    sample.to_parquet(ARTIFACTS / "demo_sample.parquet", index=False)
    metadata["demo_sample"] = {
        "rows": int(len(sample)),
        "frauds": int(sample[D.LABEL].sum()),
        "genuine_weight": genuine_weight,
        "note": (
            "Every fraud in test plus a random slice of genuine rows. Each sampled "
            "genuine row stands for genuine_weight real ones; the app passes that as "
            "sample_weight so the cost curve reflects the true 0.17% prevalence "
            "rather than the sample's enriched rate."
        ),
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))

    _write_results_markdown(results, metadata)
    print(f"\n[train] wrote artifacts/ and reports/results.md in {time.time() - t0:.0f}s")
    return 0


def _demo_sample(test: pd.DataFrame, n_genuine: int = 4000) -> tuple[pd.DataFrame, float]:
    """Rows the deployed app samples from, plus the weight that undoes the
    enrichment.

    Test-set rows only, so the demo shows the model on data it has never seen.
    All frauds are kept (there are only a hundred or so, and a demo with three
    frauds in it is not a demo), which deliberately enriches the sample. The
    returned weight is how many real genuine transactions each sampled genuine
    row stands for -- without it, every cost figure in the app is computed at
    roughly six times the true fraud rate.
    """
    fraud = test[test[D.LABEL] == 1]
    n_genuine_total = int((test[D.LABEL] == 0).sum())
    take = min(n_genuine, n_genuine_total)
    genuine = test[test[D.LABEL] == 0].sample(n=take, random_state=42)

    weight = n_genuine_total / take if take else 1.0
    combined = pd.concat([fraud, genuine]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return combined, float(weight)


def _write_results_markdown(results: pd.DataFrame, metadata: dict) -> None:
    head = metadata["headline"]
    ref = metadata["cost_reference"]

    lines = []
    if D.is_synthetic():
        lines += [D.SYNTHETIC_BANNER, ""]
    lines += [
        "# Honest evaluation",
        "",
        "Test set = **day 2 of the dataset**, held out chronologically and scored",
        "exactly once. Thresholds were chosen on the validation slice (end of day 1)",
        "and frozen before test was touched.",
        "",
        "| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | Precision there | ROC-AUC | ECE | Fit (s) |",
        "|-------|------|--------|--------|------------------|-----------------|---------|-----|---------|",
    ]
    for _, r in results.iterrows():
        role = "**shipped**" if not r["is_baseline"] else "baseline"
        lines.append(
            f"| `{r['model']}` | {role} | **{r['pr_auc']:.4f}** | "
            f"{r['pr_auc_lo95']:.3f}–{r['pr_auc_hi95']:.3f} | "
            f"{r['recall_at_0.1pct_fpr']:.3f} | {r['precision_at_0.1pct_fpr']:.3f} | "
            f"{r['roc_auc']:.4f} | {r['ece']:.4f} | {r['fit_seconds']} |"
        )

    lines += [
        "",
        "ROC-AUC is in the table only because reviewers expect it. It is close to 1",
        "for every row including the ones that are useless, which is the argument",
        "for not leading with it.",
        "",
        "## Does the model beat doing nothing?",
        "",
        "The question a bank asks. Costs are on the test set, with a missed fraud",
        "costing the transaction amount and a blocked genuine customer costing a",
        f"flat {metadata['cost_model_default']['fp_cost']:,.0f}.",
        "",
        "| Policy | Total cost on test |",
        "|--------|--------------------|",
        f"| Refund all fraud, block nobody | {ref['do_nothing_refund_all_fraud']:,.0f} |",
        f"| Block every transaction | {ref['block_every_transaction']:,.0f} |",
        f"| **Model at the chosen threshold** | **{ref['model_at_chosen_threshold']:,.0f}** |",
        "",
        "## Headline, stated carefully",
        "",
        f"- PR-AUC **{head['pr_auc']:.4f}** (95% CI {head['pr_auc_ci'][0]:.3f}–{head['pr_auc_ci'][1]:.3f})",
        f"- Recall **{head['recall_at_0.1pct_fpr']:.1%}** of frauds while blocking at most 1 in 1000 genuine transactions",
        f"- Expected calibration error **{head['ece']:.4f}**",
        "",
        "The interval is wide because the honest test set contains only",
        f"{metadata['split'][2]['frauds']} frauds. Any quote to three decimal places",
        "without that interval is overstating what this data can support.",
        "",
        "See [leakage.md](leakage.md) for what these numbers look like when the",
        "split is done wrong.",
    ]
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
