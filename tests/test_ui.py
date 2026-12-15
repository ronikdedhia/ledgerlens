"""Headless smoke tests for the Streamlit UI (streamlit.testing.AppTest)."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "ui" / "app.py")

pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "xgboost_model.joblib").exists()
    or not (ROOT / "data" / "synthetic_transactions.json").exists(),
    reason="model or synthetic data missing",
)


def _app():
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(APP, default_timeout=120)


@pytest.mark.parametrize(
    "persona", ["stable_salaried", "irregular_freelancer", "over_indebted", "gambling_risk"]
)
def test_each_persona_renders(persona):
    at = _app().run()
    at.sidebar.selectbox[0].set_value(persona).run()
    assert not at.exception, at.exception
    assert at.title[0].value.startswith("Applicant acc_" + persona)
    # Credit score, P(default), risk tier, EMI/income, history + model-card metrics
    assert len(at.metric) >= 5


def test_denied_persona_shows_notice():
    at = _app().run()
    at.sidebar.selectbox[0].set_value("gambling_risk").run()
    assert not at.exception
    assert any("Principal reasons" in c.value for c in at.code)


@pytest.mark.skipif(
    not (ROOT / "models" / "berka" / "xgboost_model.joblib").exists(),
    reason="Berka model not trained",
)
def test_berka_loan_source_shows_actual_outcome():
    at = _app().run()
    at.sidebar.radio[0].set_value("Berka loan (real)").run()
    assert not at.exception, at.exception
    at.sidebar.selectbox[0].set_value("Defaulted (B/D)").run()
    assert not at.exception, at.exception
    assert any("Actual outcome" in m.value and ("NOT repaid" in m.value or "in debt" in m.value)
               for m in at.markdown)
    assert any("berka" in c.value for c in at.caption)
    # The What-if sliders must re-score with the Berka model too
    slider = next(s for s in at.slider if s.label == "Overdrafts, 30d")
    slider.set_value(slider.max).run()
    assert not at.exception, at.exception


def test_what_if_slider_rescoring():
    at = _app().run()
    at.sidebar.selectbox[0].set_value("stable_salaried").run()
    slider = next(s for s in at.slider if s.label == "Gambling txns, 90d")
    slider.set_value(slider.max).run()
    assert not at.exception, at.exception
