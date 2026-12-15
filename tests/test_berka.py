"""Berka (real loan data) loader and model tests. Skipped if data absent."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from src import berka

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not berka.available(), reason="Berka data not downloaded")
needs_model = pytest.mark.skipif(
    not (ROOT / "models" / "berka" / "xgboost_model.joblib").exists(),
    reason="Berka model not trained",
)


def test_loan_labels():
    loans = berka.load_loans()
    assert len(loans) == 682
    assert loans["account_id"].is_unique  # one loan per account
    assert int(loans["label"].sum()) == 76  # statuses B + D
    assert set(loans.loc[loans["label"] == 1, "status"]) == {"B", "D"}


def test_owner_demographics_parsed():
    loans = berka.load_loans()
    assert set(loans["gender"]) == {"female", "male"}
    assert set(loans["age_band"]) == {"<30", "30-45", "45+"}


def test_application_has_no_look_ahead():
    loans = berka.load_loans()
    for row in loans.head(25).itertuples():
        app = berka.application(row.account_id)
        assert app["transactions"], row.loan_id
        assert max(t["raw_date"] for t in app["transactions"]) < row.date.isoformat()
        assert date.fromisoformat(app["application_date"]) < row.date
        assert app["loan_amount_requested"] == float(row.amount)


@needs_model
def test_underwrite_with_berka_model():
    from fastapi.testclient import TestClient

    from src.api import app

    loans = berka.load_loans()
    with TestClient(app) as client:
        assert "berka" in client.get("/health").json()["models_loaded"]
        for acc in (loans[loans.label == 1].iloc[0].account_id, loans[loans.label == 0].iloc[0].account_id):
            resp = client.post("/underwrite", json={**berka.application(int(acc)), "model": "berka"})
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["metadata"]["model"] == "berka"
            assert body["metadata"]["decision_thresholds"]["approved_below"] == 0.15
            assert body["decision"] in {"approved", "manual_review", "denied", "insufficient_data"}
        card = client.get("/model-card", params={"model": "berka"}).json()
        assert card["n_samples"] == 682 and card["out_of_time"]["auc"] > 0.5
        assert set(card["bias_audit"]["attributes"]) == {"gender", "age_band"}


@needs_model
def test_unknown_model_is_404():
    from fastapi.testclient import TestClient

    from src.api import app

    with TestClient(app) as client:
        assert client.get("/model-card", params={"model": "nope"}).status_code == 404
