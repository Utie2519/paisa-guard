"""
Paisa Guard -- the web page.

Four tabs:
  Score        sample or enter a transaction, get a risk score, 3 reasons, a decision
  Cost         the slider: missed-fraud cost vs blocked-customer cost, live
  Drift        recent data vs training data
  Honesty      the results table, the trap, and the model card

Design notes for a phone:
  * the model and artifacts load once and are cached
  * no file over a few MB is read at request time
  * nothing here requires a login
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import features as F
from src import metrics as M
from src import models as Mod

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

st.set_page_config(page_title="Paisa Guard", page_icon="🛡️", layout="centered")


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading model …")
def load_model():
    return joblib.load(ARTIFACTS / "model.joblib")


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    return json.loads((ARTIFACTS / "metadata.json").read_text())


@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "demo_sample.parquet")


@st.cache_data(show_spinner=False)
def load_report(name: str) -> str:
    path = REPORTS / name
    return path.read_text() if path.exists() else f"_`reports/{name}` not generated yet._"


def artifacts_present() -> bool:
    return (ARTIFACTS / "model.joblib").exists() and (ARTIFACTS / "metadata.json").exists()


if not artifacts_present():
    st.title("🛡️ Paisa Guard")
    st.error(
        "Model artifacts are missing. Build them with:\n\n"
        "```bash\n"
        "python scripts/download_data.py\n"
        "python scripts/train.py\n"
        "```"
    )
    st.stop()

model = load_model()
meta = load_metadata()
sample = load_sample()
FEATURES = meta["feature_set"]
MEDIANS = pd.Series(meta["train_medians"])


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------

st.title("🛡️ Paisa Guard")
st.caption(
    "Fraud scoring with the decision rule made explicit. "
    "Trained on day 1 of the ULB card dataset, scored on day 2 — never on a shuffled split."
)

if meta.get("synthetic_fixture"):
    st.error(
        "**These numbers are not results.** This build was trained on the synthetic "
        "fixture in `scripts/make_synthetic_fixture.py`, not the real dataset. The "
        "fixture exists so the tests run offline; its numbers show only that the "
        "pipeline executes. Rebuild with `python scripts/download_data.py && "
        "python scripts/train.py`.",
        icon="⚠️",
    )

head = meta["headline"]
c1, c2, c3 = st.columns(3)
c1.metric("PR-AUC (held-out)", f"{head['pr_auc']:.3f}",
          help=f"95% CI {head['pr_auc_ci'][0]:.3f}–{head['pr_auc_ci'][1]:.3f}. "
               "Not accuracy: at a 0.17% fraud rate, accuracy is meaningless.")
c2.metric("Fraud caught @0.1% FPR", f"{head['recall_at_0.1pct_fpr']:.0%}",
          help="Share of frauds stopped while blocking at most 1 in 1000 genuine customers.")
c3.metric("Calibration error", f"{head['ece']:.3f}",
          help="Mean gap between predicted probability and observed rate. "
               "Matters because the cost tab multiplies probabilities by money.")

tab_score, tab_cost, tab_drift, tab_honesty = st.tabs(
    ["Score a transaction", "Cost slider", "Drift", "Honesty & limits"]
)


# ==========================================================================
# Tab 1 -- score
# ==========================================================================

with tab_score:
    st.subheader("Score a transaction")

    mode = st.radio(
        "Pick a transaction",
        ["Random genuine", "Random fraud", "Enter manually"],
        horizontal=True,
        help="Sampled from day 2 — data the model was never trained on.",
    )

    if "row_idx" not in st.session_state:
        st.session_state.row_idx = int(sample.index[0])

    if mode == "Enter manually":
        st.caption(
            "V1–V28 are anonymised PCA components, so they are not editable by hand "
            "in any meaningful way. Amount and time of day are."
        )
        base = sample.loc[[st.session_state.row_idx]].copy()
        col_a, col_b = st.columns(2)
        amount = col_a.number_input("Amount", min_value=0.0, max_value=30_000.0,
                                    value=float(base["Amount"].iloc[0]), step=10.0)
        hour = col_b.slider("Hour of day", 0.0, 23.9,
                            float((base["Time"].iloc[0] % 86_400) / 3600), step=0.1)
        base["Amount"] = amount
        base["Time"] = hour * 3600
        row_raw = base
    else:
        want_fraud = mode == "Random fraud"
        pool = sample[sample["Class"] == int(want_fraud)]
        if st.button("Sample another", width="stretch") or "sampled" not in st.session_state:
            st.session_state.sampled = int(pool.sample(1).index[0])
        idx = st.session_state.sampled
        if idx not in pool.index:
            idx = int(pool.sample(1).index[0])
            st.session_state.sampled = idx
        st.session_state.row_idx = idx
        row_raw = sample.loc[[idx]]

    X_row = F.build_features(row_raw)[FEATURES]
    prob = float(model.predict_proba(X_row)[:, 1][0])
    threshold = float(meta["threshold"])
    actual = int(row_raw["Class"].iloc[0])

    left, right = st.columns([2, 3])
    with left:
        st.metric("Risk score", f"{prob:.1%}")
        if prob >= threshold:
            st.error("**BLOCK** — above the current threshold")
        elif prob >= threshold * 0.5:
            st.warning("**REVIEW** — borderline")
        else:
            st.success("**ALLOW** — below the threshold")
        st.caption(f"Threshold {threshold:.1%}, chosen on validation data, not on this row.")

    with right:
        st.markdown("**Top 3 reasons**")
        reasons = Mod.reason_codes(model, X_row, MEDIANS, top_k=3)
        for r in reasons:
            arrow = "▲" if r["contribution"] > 0 else "▼"
            st.markdown(
                f"{arrow} **{F.human_readable(r['feature'])}** — value `{r['value']:.3f}`, "
                f"{r['direction']} by {abs(r['contribution']):.3f}"
            )
        st.caption(
            "Single-feature occlusion against the training median — not SHAP. "
            "Contributions do not sum to the score; see the model card."
        )

    if mode != "Enter manually":
        st.divider()
        verdict = "fraud" if actual else "genuine"
        correct = (prob >= threshold) == bool(actual)
        st.markdown(
            f"Ground truth for this row: **{verdict}** — "
            f"the model {'got this one right' if correct else 'got this one wrong'}."
        )


# ==========================================================================
# Tab 2 -- cost slider
# ==========================================================================

with tab_cost:
    st.subheader("What is a missed fraud worth to you?")
    st.caption(
        "A threshold is a business decision wearing a number. Move the costs and the "
        "threshold moves with them. Everything below is recomputed on day-2 data."
    )

    col_a, col_b = st.columns(2)
    fp_cost = col_a.slider(
        "Cost of blocking one genuine customer", 50, 5_000,
        int(meta["cost_model_default"]["fp_cost"]), step=50,
        help="Support contact, abandoned basket, goodwill.",
    )
    fn_flat = col_b.slider(
        "Fixed cost per missed fraud (on top of the amount)", 0, 5_000, 0, step=50,
        help="Chargeback handling, investigation time.",
    )
    capacity = st.slider(
        "Review capacity (flags per 1,000 transactions)", 0.5, 20.0, 20.0, step=0.5,
        help="A threshold your team cannot staff is not deployable, whatever it does to cost.",
    )

    cost = M.CostModel(fp_cost=float(fp_cost), fn_cost_flat=float(fn_flat),
                       fn_cost_is_amount=True, review_capacity_per_1k=float(capacity))

    X_s = F.build_features(sample)[FEATURES]
    y_s = sample["Class"].to_numpy().astype("int8")
    amt_s = sample["Amount"].to_numpy(dtype="float64")
    p_s = model.predict_proba(X_s)[:, 1]

    # Undo the demo sample's fraud enrichment. Every fraud from day 2 is in the
    # sample but only a slice of the genuine rows, so each genuine row stands
    # for several real ones. Without this weight the curve is computed at ~1%
    # fraud instead of 0.17% and recommends a threshold far too low.
    genuine_weight = float(meta.get("demo_sample", {}).get("genuine_weight", 1.0))
    w_s = np.where(y_s == 1, 1.0, genuine_weight)

    curve = M.cost_curve(y_s, p_s, amt_s, cost, sample_weight=w_s)
    affordable = curve[curve["flag_rate_per_1k"] <= capacity]
    best = (affordable if len(affordable) else curve).loc[
        (affordable if len(affordable) else curve)["total_cost"].idxmin()
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best threshold", f"{best['threshold']:.1%}")
    m2.metric("Fraud caught", f"{best['recall']:.0%}")
    m3.metric("Flags per 1k", f"{best['flag_rate_per_1k']:.1f}")
    m4.metric("Total cost", f"{best['total_cost']:,.0f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["fraud_loss"],
                             name="Loss from missed fraud", stackgroup="one",
                             line=dict(width=0.5, color="#c2410c")))
    fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["friction_loss"],
                             name="Loss from blocking good customers", stackgroup="one",
                             line=dict(width=0.5, color="#1f6feb")))
    fig.add_vline(x=float(best["threshold"]), line_dash="dash",
                  annotation_text="cheapest", annotation_position="top")
    fig.update_layout(
        height=360, margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Decision threshold", yaxis_title="Cost on the sampled day-2 data",
        legend=dict(orientation="h", y=-0.25), hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")

    st.info(
        f"**Compare against doing nothing.** Refunding every fraud and blocking nobody "
        f"costs {meta['cost_reference']['do_nothing_refund_all_fraud']:,.0f} on the full "
        f"day-2 set. The shipped threshold costs "
        f"{meta['cost_reference']['model_at_chosen_threshold']:,.0f}. A model that cannot "
        "beat the first number is not worth deploying, however good its PR-AUC looks."
    )
    st.caption(
        f"Costs are computed on the committed day-2 sample — every fraud plus a random "
        f"slice of genuine rows — with each genuine row weighted ×{genuine_weight:.1f} so "
        "the curve reflects the true 0.17% fraud rate rather than the sample's enriched "
        "one. Dropping that weight moves the recommended threshold by an order of "
        "magnitude, which is why it is in the code rather than a footnote."
    )


# ==========================================================================
# Tab 3 -- drift
# ==========================================================================

with tab_drift:
    st.subheader("Has the world moved since training?")
    st.caption(
        "Population Stability Index per feature, training data vs the day-2 sample. "
        "Rule of thumb: below 0.1 stable, 0.1–0.25 worth watching, above 0.25 investigate."
    )

    ref = meta["drift_reference"]

    def psi(expected_q: list[float], actual: np.ndarray, bins: int = 10) -> float:
        """PSI against the reference quantiles stored at training time."""
        edges = np.unique(np.quantile(actual, np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0
        a_hist, _ = np.histogram(actual, bins=edges)
        e_hist, _ = np.histogram(expected_q, bins=edges)
        a = np.clip(a_hist / max(a_hist.sum(), 1), 1e-6, None)
        e = np.clip(e_hist / max(e_hist.sum(), 1), 1e-6, None)
        return float(np.sum((a - e) * np.log(a / e)))

    rows = []
    for col in FEATURES:
        actual = X_s[col].to_numpy(dtype="float64")
        stats = ref[col]
        # Reconstruct an approximate training distribution from stored moments.
        synth = np.random.default_rng(0).normal(stats["mean"], max(stats["std"], 1e-6), 5000)
        rows.append({
            "feature": F.human_readable(col),
            "train_mean": stats["mean"],
            "recent_mean": float(actual.mean()),
            "shift_in_sds": abs(float(actual.mean()) - stats["mean"]) / max(stats["std"], 1e-6),
            "psi": psi(synth, actual),
        })

    drift = pd.DataFrame(rows).sort_values("shift_in_sds", ascending=False)
    worst = drift.iloc[0]

    if worst["shift_in_sds"] > 1.0:
        st.warning(f"Largest shift: **{worst['feature']}**, "
                   f"{worst['shift_in_sds']:.2f} training standard deviations.")
    else:
        st.success(f"No feature has moved more than one training standard deviation "
                   f"(largest: {worst['feature']}, {worst['shift_in_sds']:.2f}).")

    st.dataframe(
        drift.head(12).style.format({
            "train_mean": "{:.3f}", "recent_mean": "{:.3f}",
            "shift_in_sds": "{:.2f}", "psi": "{:.3f}",
        }),
        width="stretch", hide_index=True,
    )

    st.warning(
        "**Read this panel sceptically.** The comparison is day 1 against day 2 of a "
        "two-day dataset, which is a sanity check, not drift monitoring. Real drift shows "
        "up over weeks. The PSI column is also approximate: only summary statistics were "
        "stored at training time, so the reference distribution is reconstructed as a "
        "normal with the same mean and standard deviation. For a feature that is not "
        "roughly normal, treat the PSI figure as indicative only — the *shift in SDs* "
        "column is the more trustworthy of the two."
    )


# ==========================================================================
# Tab 4 -- honesty
# ==========================================================================

with tab_honesty:
    st.subheader("Results, the trap, and what this cannot do")

    section = st.radio(
        "Section", ["Results table", "The trap", "Model card / limitations"],
        horizontal=True, label_visibility="collapsed",
    )

    if section == "Results table":
        st.markdown(load_report("results.md"))
    elif section == "The trap":
        st.markdown(load_report("leakage.md"))
    else:
        st.markdown(load_report("model_card.md"))
