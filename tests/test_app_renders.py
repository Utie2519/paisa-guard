"""
The app must render without raising, on every tab.

A Streamlit health check returning 'ok' says the server booted, not that the
script ran. AppTest executes the script headlessly and collects exceptions,
which is the difference between "it starts" and "it works".
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ARTIFACTS = ROOT / "artifacts"

needs_artifacts = pytest.mark.skipif(
    not (ARTIFACTS / "model.joblib").exists(),
    reason="run scripts/train.py first",
)


@needs_artifacts
def test_app_runs_clean():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, [str(e) for e in at.exception]


@needs_artifacts
def test_every_tab_section_renders():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception

    # The honesty tab's section picker is the last radio on the page.
    sections = at.radio[-1]
    for label in ["Results table", "The trap", "Model card / limitations"]:
        sections.set_value(label).run()
        assert not at.exception, (label, [str(e) for e in at.exception])


def _best_threshold(at) -> float:
    raw = [m.value for m in at.metric if m.label == "Best threshold"][0]
    return float(str(raw).rstrip("%"))


@needs_artifacts
def test_cost_slider_moves_the_threshold_the_right_way():
    """Raising the cost of blocking a genuine customer must not *lower* the bar
    for blocking people.

    Monotonicity rather than strict inequality, deliberately. On a fixture
    where the classes separate cleanly there is a band of thresholds that all
    cost zero, so every one of them is optimal and the recommendation can
    legitimately stay put. Asserting strict movement would make this test pass
    or fail on how separable the data happens to be, which is not what is being
    checked. On the real dataset the thresholds do move; the invariant that
    must hold on any dataset is the direction.
    """
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception

    fp_slider = at.slider[0]           # cost of blocking a genuine customer

    fp_slider.set_value(50).run()
    cheap = _best_threshold(at)

    fp_slider.set_value(5000).run()
    costly = _best_threshold(at)

    assert costly >= cheap, (
        f"raising the cost of a false positive 100x lowered the threshold "
        f"from {cheap} to {costly}; the cost model has its sign backwards"
    )


@needs_artifacts
def test_synthetic_build_is_labelled_in_the_app():
    """If the artifacts were built from the fixture, the app must say so.

    This guard is the reason the project cannot accidentally ship a results
    table built from generated data. A banner nobody tests is a banner that
    quietly stops rendering after a refactor, so it is asserted here.
    """
    import json

    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception

    banners = " ".join(e.value for e in at.error)
    if meta.get("synthetic_fixture"):
        assert "not results" in banners.lower(), (
            "artifacts came from the synthetic fixture but the app does not say so"
        )
    else:
        assert "not results" not in banners.lower(), (
            "artifacts came from real data but the app claims they are synthetic"
        )
