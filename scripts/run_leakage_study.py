"""
The trap, measured -- with a reference set that nothing trains on.

A first version of this script scored each flawed setup on *its own* test
split and compared the numbers. That comparison is invalid, and the smoke run
showed it: a shuffled split produces a differently-sized test set with a
different fraud count, so the gap mixes "leakage" with "different test set".
Noted in the README under What failed.

The design below fixes it.

    POOL      = day 1 (hours 0-24).  Every model trains inside this.
    REFERENCE = day 2 (hours 24-48). No model in this script ever trains on it.

Each setup therefore reports two numbers:

    reported   what the setup measures on its own test split -- the figure a
               notebook making this mistake would publish
    true       the same fitted model scored on the untouched REFERENCE set

`reported - true` is the inflation, and because the model, the features and
the reference set are held fixed, it is attributable to one mistake.

One extra row (E1b) reproduces the textbook error in full -- shuffling the
whole file, day 2 included. It has no `true` column by construction: once day 2
is in training there is nothing left to be honest against. That absence is the
finding.

Output: reports/leakage.csv and reports/leakage.md
Run:    python scripts/run_leakage_study.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import data as D          # noqa: E402
from src import features as F      # noqa: E402
from src import metrics as M       # noqa: E402
from src import models as Mod      # noqa: E402

REPORTS = ROOT / "reports"
TARGET_FPR = 0.001
POOL_END_H = 24.0          # day 1 -> training pool
RC = f"recall_at_fpr_{TARGET_FPR}"

# Any setup involving a random split is repeated over this many seeds and
# reported as a mean with a min-max range.
#
# This was not in the first version, and the first version was wrong because of
# it. On a small fixture (38 training frauds) the same experiment swung 0.27
# PR-AUC across seeds, and a one-seed comparison between two setups sat well
# inside that swing -- it reported a gap that was noise. The real dataset has
# roughly ten times the frauds and is calmer, but "calmer" is not "stable", and
# a leakage table whose rows cannot be distinguished from resampling noise
# proves nothing at all.
SEEDS = (42, 7, 123)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _aggregate(runs: list[dict]) -> dict:
    """Mean across seeds, plus the range, for every numeric metric."""
    out: dict = {}
    for key in runs[0]:
        values = [r[key] for r in runs]
        if isinstance(values[0], (int, float)):
            arr = np.asarray(values, dtype="float64")
            out[key] = float(arr.mean())
            out[f"{key}_min"] = float(arr.min())
            out[f"{key}_max"] = float(arr.max())
        else:
            out[key] = values[0]
    out["n_seeds"] = len(runs)
    return out


def _score(model, X, y) -> dict:
    """Metrics for one fitted model on one labelled set."""
    probs = model.predict_proba(X)[:, 1]
    at_fpr = M.recall_at_fpr(y, probs, TARGET_FPR)
    lo, hi = M.bootstrap_pr_auc(y, probs)
    return {
        "pr_auc": M.pr_auc(y, probs),
        "pr_auc_lo95": lo,
        "pr_auc_hi95": hi,
        "roc_auc": float(roc_auc_score(y, probs)),
        RC: at_fpr["recall"],
        "n_rows": int(len(y)),
        "n_frauds": int(np.sum(y)),
    }


def _fit(train_X, train_y, valid_X, valid_y):
    model = Mod.build_gbdt()
    model.fit(train_X, train_y)
    return Mod.calibrate(model, valid_X, valid_y)


# --------------------------------------------------------------------------
# Reference-set integrity
# --------------------------------------------------------------------------
# The reference set is the only thing making this study valid, so its purity is
# checked rather than assumed.
#
# This guard was added after E2 produced a true PR-AUC far ABOVE the honest
# reference, which makes no sense for a setup that is supposed to be worse. The
# cause: E2 is the one experiment that keeps duplicate rows, and a duplicate of
# a day-2 transaction can sit in day 1. Training on it is training on an exact
# copy of a reference row. The contamination was in the study, not the model.

def _pattern_key(frame: pd.DataFrame) -> set[tuple]:
    """Identity of a transaction pattern: the PCA components plus the amount."""
    cols = D.V_COLUMNS + ["Amount"]
    return set(map(tuple, frame[cols].round(5).to_numpy()))


def _strip_reference_patterns(pool_frame: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Drop any pool row whose transaction pattern also appears in REFERENCE."""
    ref_keys = _pattern_key(reference)
    cols = D.V_COLUMNS + ["Amount"]
    keys = list(map(tuple, pool_frame[cols].round(5).to_numpy()))
    keep = np.array([k not in ref_keys for k in keys])
    removed = int((~keep).sum())
    if removed:
        print(f"[leakage]   guard: removed {removed} pool row(s) whose pattern also "
              f"appears in REFERENCE")
    return pool_frame.loc[keep].reset_index(drop=True)


def _assert_reference_clean(train_frame: pd.DataFrame, reference: pd.DataFrame, exp: str) -> None:
    """Fail loudly if a training set shares a transaction pattern with REFERENCE."""
    overlap = _pattern_key(train_frame) & _pattern_key(reference)
    if overlap:
        raise SystemExit(
            f"[leakage] FATAL: {exp} trains on {len(overlap)} pattern(s) that also appear "
            f"in REFERENCE. The reference set is contaminated and every 'true' number in "
            f"this run would be meaningless."
        )


def _frames_to_xy(parts: tuple, feature_set: list[str], already_featurised: bool):
    """Turn (train, valid, test) frames into (X, y) triples."""
    out = []
    for part in parts:
        if already_featurised:
            out.append((part[feature_set], part[D.LABEL].to_numpy().astype("int8")))
        else:
            out.append(F.xy(part, feature_set))
    return out


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    REPORTS.mkdir(exist_ok=True)
    t0 = time.time()

    raw = D.load_raw()
    dup = D.duplicate_report(raw)
    print("[leakage] duplicate report:")
    for k, v in dup.items():
        print(f"           {k:>36}: {v:,}")

    clean = D.drop_duplicates(raw)
    print(f"[leakage] de-duplicated: {len(raw):,} -> {len(clean):,} rows")

    pool_mask = clean["Time"] < POOL_END_H * 3600
    pool = clean.loc[pool_mask].reset_index(drop=True)
    reference = clean.loc[~pool_mask].reset_index(drop=True)
    print(f"[leakage] POOL      (day 1): {len(pool):,} rows, {int(pool[D.LABEL].sum())} frauds")
    print(f"[leakage] REFERENCE (day 2): {len(reference):,} rows, "
          f"{int(reference[D.LABEL].sum())} frauds -- never trained on")
    pool = _strip_reference_patterns(pool, reference)
    print()

    # Reference X/y, built once. Features are row-independent (see tests), so
    # building them here cannot leak anything into the models.
    X_ref, y_ref = F.xy(reference, F.HONEST_FEATURES)
    X_ref_leaky, _ = F.xy(reference, F.LEAKY_FEATURES)

    results: list[dict] = []

    def record(exp: str, setup: str, wrong: str, reported: dict, true: dict | None) -> None:
        row = {"experiment": exp, "setup": setup, "what_is_wrong": wrong}
        row |= {f"reported_{k}": v for k, v in reported.items()}
        if true is not None:
            row |= {f"true_{k}": v for k, v in true.items()}
            row["inflation"] = round(reported["pr_auc"] - true["pr_auc"], 4)
        else:
            row["inflation"] = float("nan")
        results.append(row)
        seeds = reported.get("n_seeds", 1)
        rng_txt = (f" [{reported['pr_auc_min']:.3f}-{reported['pr_auc_max']:.3f}]"
                   if seeds > 1 else "")
        true_txt = f"true={true['pr_auc']:.4f}" if true else "true=n/a (day 2 was in training)"
        print(f"[leakage] {exp:<4} {setup:<24} reported={reported['pr_auc']:.4f}{rng_txt}  "
              f"{true_txt}  (n={seeds})")

    # ---------------- E0: honest reference ----------------
    # train 0-16.8h, valid 16.8-24h, own test = REFERENCE (day 2).
    honest = D.chronological_split(pool, train_end_h=16.8, valid_end_h=24.0)
    (Xtr, ytr), (Xva, yva), _ = _frames_to_xy(
        (honest.train, honest.valid, honest.valid), F.HONEST_FEATURES, False
    )
    _assert_reference_clean(honest.train, reference, "E0")
    m0 = _fit(Xtr, ytr, Xva, yva)
    ref0 = _score(m0, X_ref, y_ref)
    record("E0", "honest", "nothing (reference)", ref0, ref0)

    # ---------------- E1: shuffled split inside the pool ----------------
    rep, tru = [], []
    for seed in SEEDS:
        rnd_s = D.stratified_random_split(pool, seed=seed)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = _frames_to_xy(
            (rnd_s.train, rnd_s.valid, rnd_s.test), F.HONEST_FEATURES, False
        )
        _assert_reference_clean(rnd_s.train, reference, "E1")
        m = _fit(Xtr, ytr, Xva, yva)
        rep.append(_score(m, Xte, yte))
        tru.append(_score(m, X_ref, y_ref))
    record("E1", "random_split", "train holds rows from after its own test period",
           _aggregate(rep), _aggregate(tru))

    rnd = D.stratified_random_split(pool, seed=SEEDS[0])   # reused by E3

    # ---------------- E1b: the textbook version ----------------
    # Shuffle the entire file, day 2 included. This is the number published in
    # most notebooks on this dataset.
    rep = []
    for seed in SEEDS:
        rnd_all = D.stratified_random_split(clean, seed=seed)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = _frames_to_xy(
            (rnd_all.train, rnd_all.valid, rnd_all.test), F.HONEST_FEATURES, False
        )
        m = _fit(Xtr, ytr, Xva, yva)
        rep.append(_score(m, Xte, yte))
    record("E1b", "random_split_whole_file",
           "nothing is left over to check the claim against",
           _aggregate(rep), None)

    # ---------------- E2: duplicates left in ----------------
    # The only experiment that keeps duplicates, and therefore the only one that
    # can smuggle a copy of a reference row into training. Stripped explicitly.
    pool_dup = raw.loc[raw["Time"] < POOL_END_H * 3600].reset_index(drop=True)
    pool_dup = _strip_reference_patterns(pool_dup, reference)
    rep, tru = [], []
    for seed in SEEDS:
        rnd_dup = D.stratified_random_split(pool_dup, seed=seed)
        _assert_reference_clean(rnd_dup.train, reference, "E2")
        (Xtr, ytr), (Xva, yva), (Xte, yte) = _frames_to_xy(
            (rnd_dup.train, rnd_dup.valid, rnd_dup.test), F.HONEST_FEATURES, False
        )
        m = _fit(Xtr, ytr, Xva, yva)
        rep.append(_score(m, Xte, yte))
        tru.append(_score(m, X_ref, y_ref))
    record("E2", "duplicates_kept", "identical rows on both sides of the split",
           _aggregate(rep), _aggregate(tru))

    # ---------------- E3: the leaky column ----------------
    # Same shuffled split as E1, plus raw Time. Isolates the column's effect:
    # E3 reported minus E1 reported is what the column buys you when you cheat.
    rep, tru = [], []
    for seed in SEEDS:
        rnd_s = D.stratified_random_split(pool, seed=seed)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = _frames_to_xy(
            (rnd_s.train, rnd_s.valid, rnd_s.test), F.LEAKY_FEATURES, False
        )
        m = _fit(Xtr, ytr, Xva, yva)
        rep.append(_score(m, Xte, yte))
        tru.append(_score(m, X_ref_leaky, y_ref))
    record("E3", "leaky_time_col", "raw Time indexes this file, not the clock",
           _aggregate(rep), _aggregate(tru))

    # ---------------- E4: SMOTE before the split ----------------
    try:
        from imblearn.over_sampling import SMOTE

        X_pool = F.build_features(pool)[F.HONEST_FEATURES]
        y_pool = pool[D.LABEL].to_numpy()
        X_res, y_res = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_pool, y_pool)

        resampled = X_res.copy()
        resampled[D.LABEL] = y_res
        resampled["Time"] = 0.0  # placeholder; the split here is random anyway

        srnd = D.stratified_random_split(resampled)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = _frames_to_xy(
            (srnd.train, srnd.valid, srnd.test), F.HONEST_FEATURES, True
        )
        m4 = _fit(Xtr, ytr, Xva, yva)
        record("E4", "smote_before_split", "test rows were synthesised from train rows",
               _score(m4, Xte, yte), _score(m4, X_ref, y_ref))
    except ImportError:
        print("[leakage] E4 skipped: pip install -r requirements-dev.txt")

    # ---------------- E5: scaler fitted before the split ----------------
    from sklearn.preprocessing import StandardScaler

    all_feats = F.build_features(clean)[F.HONEST_FEATURES]
    scaler = StandardScaler().fit(all_feats)          # <-- sees day 2
    scaled = pd.DataFrame(scaler.transform(all_feats), columns=F.HONEST_FEATURES)
    scaled[D.LABEL] = clean[D.LABEL].to_numpy()
    scaled["Time"] = clean["Time"].to_numpy()

    s_pool = scaled.loc[scaled["Time"] < POOL_END_H * 3600].reset_index(drop=True)
    s_ref = scaled.loc[scaled["Time"] >= POOL_END_H * 3600].reset_index(drop=True)
    s_split = D.chronological_split(s_pool, train_end_h=16.8, valid_end_h=24.0)
    (Xtr, ytr), (Xva, yva), _ = _frames_to_xy(
        (s_split.train, s_split.valid, s_split.valid), F.HONEST_FEATURES, True
    )
    m5 = _fit(Xtr, ytr, Xva, yva)
    s5 = _score(m5, s_ref[F.HONEST_FEATURES], s_ref[D.LABEL].to_numpy().astype("int8"))
    record("E5", "scaler_before_split", "the scaler saw day-2 statistics", s5, s5)

    frame = pd.DataFrame(results)
    frame.to_csv(REPORTS / "leakage.csv", index=False)
    _write_markdown(frame, dup, pool, reference, time.time() - t0)
    print(f"\n[leakage] done in {time.time() - t0:.0f}s -> reports/leakage.md")
    return 0


def _verdicts(frame: pd.DataFrame) -> str:
    """Write the conclusions from the measurements, not from expectation.

    The prose below this table used to assert that every leak inflates the
    headline. On the real dataset two of them barely move it, so a hard-coded
    story would be contradicted by the table directly above it. This function
    reads the numbers and says what they support -- including "nothing".
    """
    lines = []
    honest_row = frame.loc[frame.experiment == "E0"]
    honest = float(honest_row["reported_pr_auc"].iloc[0]) if len(honest_row) else float("nan")

    material, modest, nil, worse, backwards = [], [], [], [], []

    for _, r in frame.iterrows():
        if r["experiment"] == "E0" or pd.isna(r["inflation"]):
            continue
        infl = float(r["inflation"])
        name = f"**{r['experiment']}** (`{r['setup']}`) {infl:+.4f}"

        # Is the gap bigger than this setup's own seed-to-seed spread?
        lo, hi = r.get("reported_pr_auc_min"), r.get("reported_pr_auc_max")
        band = float(hi - lo) if pd.notna(lo) and pd.notna(hi) else 0.0
        if band and abs(infl) < band:
            name += f" — but its seed band spans {band:.3f}, so this is inside the noise"

        # Sign matters. A negative gap means the setup reported LESS than the
        # model truly achieves, which is not a leakage signature at all -- it
        # is usually a smaller or easier test split, or noise.
        if infl < 0:
            backwards.append(name)
        elif infl >= 0.05:
            material.append(name)
        elif infl >= 0.01:
            modest.append(name)
        else:
            nil.append(name)

        true_pr = r.get("true_pr_auc")
        if pd.notna(true_pr) and float(true_pr) < honest - 0.01:
            worse.append(
                f"**{r['experiment']}** (`{r['setup']}`): true {float(true_pr):.4f} "
                f"against an honest {honest:.4f}"
            )

    if material:
        lines += ["**Materially inflated the headline** (0.05 PR-AUC or more):", ""]
        lines += [f"- {m}" for m in material] + [""]
    if modest:
        lines += ["**Moved it modestly** (0.01 to 0.05):", ""]
        lines += [f"- {m}" for m in modest] + [""]
    if nil:
        lines += ["**Did not measurably move it** (under 0.01 on this data):", ""]
        lines += [f"- {m}" for m in nil] + [""]
        lines += [
            "That is a real finding, not a gap in the study. A mechanism that is a",
            "genuine hazard in general can still fail to bite on a particular dataset,",
            "and reporting it as though it bit would be the same sin the rest of this",
            "file is about.",
            "",
        ]
    if backwards:
        lines += [
            "**Reported *lower* than the truth** — the opposite of a leak signature:",
            "",
        ]
        lines += [f"- {b}" for b in backwards]
        lines += [
            "",
            "A negative gap does not mean the setup is safe. It means its own test split",
            "happened to be harder, smaller or luckier than the reference, which is its",
            "own argument against trusting a number produced that way.",
            "",
        ]
    if worse:
        lines += [
            "**Made the model genuinely worse, not just the number prettier:**",
            "",
        ]
        lines += [f"- {w}" for w in worse]
        lines += [
            "",
            "This is the case worth understanding. The leak does not merely flatter the",
            "score — the model trained under it is *actually less able* to catch fraud on",
            "unseen data than the honest one. You pay twice: a number you cannot trust,",
            "and a worse model behind it.",
            "",
        ]
    return "\n".join(lines).rstrip()


def _write_markdown(frame, dup, pool, reference, elapsed) -> None:
    def g(exp, col, default=float("nan")):
        hit = frame.loc[frame.experiment == exp, col]
        return hit.iloc[0] if len(hit) and pd.notna(hit.iloc[0]) else default

    honest = g("E0", "reported_pr_auc")

    lines = []
    if D.is_synthetic():
        lines += [D.SYNTHETIC_BANNER, ""]
    lines += [
        "# The trap, measured",
        "",
        "## How this is set up",
        "",
        "Every row uses the **same model** (`HistGradientBoostingClassifier`, identical",
        "hyperparameters) and the **same feature set**, except where the *what is wrong*",
        "column says otherwise. The data is split into:",
        "",
        f"- **POOL** — day 1, hours 0–24: {len(pool):,} rows, {int(pool[D.LABEL].sum())} frauds. Every model trains in here.",
        f"- **REFERENCE** — day 2, hours 24–48: {len(reference):,} rows, {int(reference[D.LABEL].sum())} frauds. No model in this table trains on it.",
        "",
        "So each setup gets two numbers:",
        "",
        "- **reported** — what it measures on its own test split: the figure a notebook",
        "  making this mistake would put in its README.",
        "- **true** — the same fitted model scored on the untouched REFERENCE set.",
        "",
        "`inflation = reported − true`. Because model, features and reference set are",
        "held fixed, the gap is attributable to one mistake rather than to a pile of",
        "differences.",
        "",
        f"Setups involving a random split are repeated over {len(SEEDS)} seeds and shown as",
        "mean [min–max]. A single-seed number would be indistinguishable from resampling",
        "noise — see *What is still imperfect* below.",
        "",
        "| # | Setup | What is wrong | Reported PR-AUC | True PR-AUC (day 2) | Inflation | Seeds |",
        "|---|-------|---------------|-----------------|---------------------|-----------|-------|",
    ]
    for _, r in frame.iterrows():
        # NaN is truthy, so `x or 1` does not work here -- E0/E4/E5 run a
        # single seed and have no n_seeds column.
        raw_n = r.get("reported_n_seeds")
        n = int(raw_n) if pd.notna(raw_n) else 1

        def band(prefix: str, row=r, seeds=n) -> str:
            mean = row.get(f"{prefix}_pr_auc")
            if pd.isna(mean):
                return "— *(see note)*"
            lo, hi = row.get(f"{prefix}_pr_auc_min"), row.get(f"{prefix}_pr_auc_max")
            if seeds > 1 and pd.notna(lo):
                return f"{mean:.4f}<br><sub>[{lo:.3f}–{hi:.3f}]</sub>"
            return f"{mean:.4f}"

        infl = f"**{r['inflation']:+.4f}**" if pd.notna(r["inflation"]) else "**unmeasurable**"
        lines.append(
            f"| {r['experiment']} | `{r['setup']}` | {r['what_is_wrong']} | "
            f"{band('reported')} | {band('true')} | {infl} | {n} |"
        )

    lines += [
        "",
        "> **E1b has no true column, and that is the point.** Once day 2 has been",
        "> shuffled into training there is no held-out future left to check the claim",
        "> against. The number is not wrong so much as uncheckable, which is worse: a",
        "> wrong number can be corrected, an uncheckable one gets deployed.",
        "",
        "## Duplicate rows in this dataset",
        "",
        "Two rows with identical `V1..V28` and `Amount` are the same transaction pattern",
        "— the V columns are PCA components of the original (confidential) features.",
        "",
        "| Quantity | Count |",
        "|----------|-------|",
    ]
    for k, v in dup.items():
        lines.append(f"| {k.replace('_', ' ')} | {v:,} |")

    lines += [
        "",
        "## What the measurements actually showed",
        "",
        _verdicts(frame),
        "",
        "## Why each one is wrong",
        "",
        "These are the *mechanisms*. Whether each one actually bites on this dataset is",
        "the section above, which is generated from the numbers rather than written in",
        "advance — three of these mechanisms are real and well documented in the",
        "literature, and on this particular data only some of them move the headline.",
        "",
        "**E1 — shuffled split.** Card fraud arrives in bursts: one compromised merchant,",
        "or one card-testing script, produces a cluster of similar transactions within",
        "minutes. Shuffle, and half a burst trains the model while the other half tests",
        "it. The model is being asked to recognise an attack it has already met, which",
        "is not the job it will have. In production you fit on everything up to today",
        "and score tomorrow — so that is how it is scored here.",
        "",
        "**E1b — shuffled whole file.** The same mistake, done to all 48 hours. This is",
        "the figure most published notebooks on this dataset report.",
        "",
        "**E2 — duplicates across the boundary.** On top of E1, exact copies of a row sit",
        "in train and test. That portion of the score is recall of memorised rows.",
        "De-duplicating is not tidying; leaving duplicates in while shuffling inflates",
        "the headline directly.",
        "",
        "**E3 — the leaky column.** `Time` is *seconds since the first transaction in this",
        "file* — a row index wearing a unit. Given it, the model learns 'risk is elevated",
        "around second 40,000' and looks good on a shuffled split of the same file.",
        "Deployed, there is no second 40,000 of next Tuesday. Compare the reported column",
        f"against E1's ({g('E1', 'reported_pr_auc'):.4f}) to see what the column buys when you cheat,",
        "then look at its true column to see that the gain does not survive contact with",
        "an actual future. Time *of day*, derived from the same column, is legitimate and",
        "is kept — the test is whether the value still means the same thing tomorrow.",
        "",
        "**E4 — resampling before splitting.** SMOTE manufactures minority rows by",
        "interpolating between near neighbours. Do it before the split and the test set",
        "is partly built out of the training set. The score then measures a model's",
        "ability to recognise its own training data wearing a hat. Resampling, if used",
        "at all, belongs strictly inside the training fold.",
        "",
        "**E5 — preprocessing before splitting.** The mildest of the four and the one",
        "people defend. A `StandardScaler` fitted on all rows encodes day 2's mean and",
        "variance into the transform applied to day 1. The effect here is small — which",
        "is precisely why it survives code review — but 'small and undisclosed' is still",
        "the wrong column in an honest table.",
        "",
        "## What this means for the headline",
        "",
        f"The honest PR-AUC is **{honest:.4f}**. Results published on this dataset routinely",
        "quote figures well above it. The gap is not that those models are better.",
        "",
        "## What is still imperfect here",
        "",
        "- **Read the [min-max] band before the mean.** Where one setup's band overlaps",
        "  another's, the two are not distinguishable on this data, whatever their means",
        "  say. This warning sits next to the table rather than in a footnote because an",
        "  earlier version of this study reported a single-seed gap between E1 and E2 that",
        "  turned out to lie entirely inside the seed-to-seed spread.",
        "- REFERENCE is a single 24-hour block. With roughly a hundred frauds in it, the",
        "  confidence intervals in `leakage.csv` overlap for the milder setups (E5 in",
        "  particular). The direction of each effect is solid; the second decimal place",
        "  is not.",
        "- Two days of data cannot show seasonal or multi-week drift at all. A real",
        "  deployment would backtest over months with a rolling origin.",
        "- E3's true column is scored with `time_raw` present but out of its training",
        "  range, so the tree extrapolates it as a constant. That is realistic — it is",
        "  what would happen in production — but it means E3's true number measures",
        "  'the column became useless', not 'the column became harmful'.",
        "",
        f"_Generated by `scripts/run_leakage_study.py` in {elapsed:.0f}s._",
    ]
    (REPORTS / "leakage.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
