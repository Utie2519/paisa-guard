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

    # Read the slider's own bounds rather than hard-coding numbers. An earlier
    # version fed 5000 to a slider whose range had been narrowed to 1-500 while
    # the cost model was rescaled into euros. Streamlit clamped the value, the
    # threshold moved the other way, and this test reported that the cost model
    # had its sign backwards. It did not. A test that cannot see its own inputs
    # land can produce a confident, specific, false diagnosis.
    lo, hi = int(fp_slider.min), int(fp_slider.max)
    assert lo < hi, "false-positive cost slider has a degenerate range"

    def apply(value):
        """Set the slider, and verify the value landed before using it."""
        at.slider[0].set_value(value).run()
        assert not at.exception, [str(e) for e in at.exception]
        landed = at.slider[0].value
        assert landed == value, (
            f"slider did not take {value} (it reports {landed}); the value is "
            f"probably outside [{at.slider[0].min}, {at.slider[0].max}]"
        )
        return _best_threshold(at)

    cheap = apply(lo)
    costly = apply(hi)

    assert costly >= cheap, (
        f"raising the cost of a false positive from {lo} to {hi} lowered the "
        f"recommended threshold from {cheap} to {costly}; the cost model has "
        f"its sign backwards"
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
