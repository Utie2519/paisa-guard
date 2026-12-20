# Submission checklist

Maps each requirement in the brief to where it is satisfied. Work through the
**TODO** items before submitting.

## Required of every submission

| # | Requirement | Status |
|---|-------------|--------|
| 1 | Live demo URL, no login, loads in <60 s | **TODO — deploy.** Free-tier sleep behaviour is documented in the README as required. |
| 2 | Public GitHub repo with README (problem, approach, 3-command run, results table) | Done — `README.md`. **TODO: push.** |
| 2 | Requirements file | Done — `requirements.txt` (runtime) and `requirements-dev.txt`. |
| 2 | Data download script | Done — `scripts/download_data.py`. |
| 2 | No large datasets committed | Done — `data/` is gitignored. Only sub-1 MB model artifacts are committed, with the reasoning in `.gitignore`. |
| 3 | Limitations / Model Card page **inside the webpage** | Done — *Honesty & limits* tab → *Model card*, served from `reports/model_card.md`. |
| 4 | One honest evaluation table, held-out test, ≥2 baselines | Done — `reports/results.md`. Three model baselines plus two policy baselines. |
| 5 | "What failed" section in the README | Done — eight entries, including two of my own methodology bugs. |
| 6 | ≥8 meaningful commits | Done — see `git log`. |

## Problem-specific (A3)

| Requirement | Where |
|-------------|-------|
| Transaction simulator page | *Score a transaction* tab — sample a genuine or fraudulent row from day 2, or enter amount and time by hand. |
| Risk score | Calibrated probability, not a raw margin. |
| Top 3 reasons | Occlusion-based reason codes, with the "this is not SHAP" caveat stated in the UI and the model card. |
| Decision | Allow / review / block against a threshold chosen on validation. |
| Cost slider that moves the threshold and updates expected loss live | *Cost slider* tab. |
| Drift panel comparing recent with training data | *Drift* tab, labelled a sanity check rather than monitoring, with the reason. |
| **The trap:** time-based split, explain which columns leak | `reports/leakage.md` — four leaks measured against an untouched reference set. |
| PR-AUC (not accuracy) | Reported everywhere; accuracy appears nowhere. |
| Recall at a fixed false-positive rate | 0.1% FPR, in every table. |
| Expected-cost curve | *Cost slider* tab, plotted against flag rate per 1,000. |
| *Stretch:* retraining trigger on drift | **Not attempted, deliberately.** Reasoning in the README: two days of data cannot demonstrate drift, so a trigger built on it would be theatre. |

## Before you submit

- [ ] `python scripts/download_data.py` — real data, which clears the synthetic banners
- [ ] `python scripts/train.py && python scripts/update_readme_table.py`
- [ ] `python scripts/run_leakage_study.py`
- [ ] `pytest -q` — 16 tests
- [ ] Confirm no "THESE NUMBERS ARE NOT RESULTS" banner survives anywhere:
      `grep -ri "not results" README.md reports/`
- [ ] Deploy, then paste the URL into the README's **Live demo** line
- [ ] Open the deployed URL **on a phone** and check it loads
- [ ] Rewrite the AI-assistance disclosure to match what you actually did
- [ ] Read `reports/leakage.md` and `src/data.py` closely — that is the interview

## Google Form fields

Collect these before opening the form: live demo URL, GitHub repo URL, the
problem chosen (A3 — Paisa Guard), and the AI-assistance disclosure.
