"""Inject the generated results table into README.md between the markers.

Keeps the README table and reports/results.csv from drifting apart, which is
the usual way a results table ends up quoting numbers no longer produced by
the code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"


def main() -> int:
    csv = ROOT / "reports" / "results.csv"
    if not csv.exists():
        print("[readme] reports/results.csv missing; run scripts/train.py first")
        return 1

    df = pd.read_csv(csv)

    lines = []
    meta = ROOT / "artifacts" / "metadata.json"
    if meta.exists() and json.loads(meta.read_text()).get("synthetic_fixture"):
        lines += [
            "> ⚠️ **Generated from the synthetic fixture, not the real dataset.** "
            "These numbers only show that the pipeline runs. "
            "Rebuild with `python scripts/download_data.py && python scripts/train.py`.",
            "",
        ]

    lines += [
        "| Model | Role | PR-AUC | 95% CI | Recall @0.1% FPR | ECE |",
        "|-------|------|--------|--------|------------------|-----|",
    ]
    for _, r in df.iterrows():
        role = "baseline" if r["is_baseline"] else "**shipped**"
        lines.append(
            f"| `{r['model']}` | {role} | **{r['pr_auc']:.4f}** | "
            f"{r['pr_auc_lo95']:.3f}–{r['pr_auc_hi95']:.3f} | "
            f"{r['recall_at_0.1pct_fpr']:.3f} | {r['ece']:.4f} |"
        )

    readme = ROOT / "README.md"
    text = readme.read_text()
    head, _, rest = text.partition(START)
    _, _, tail = rest.partition(END)
    readme.write_text(f"{head}{START}\n" + "\n".join(lines) + f"\n{END}{tail}")
    print(f"[readme] results table updated ({len(df)} models)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
