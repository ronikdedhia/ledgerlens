"""
Pytest suite verifying feature math, edge cases, and adverse action determinism.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.adverse_action import (
    build_adverse_action_report,
    map_shap_to_reasons,
    shap_dict_to_explainable,
)
from pydantic import ValidationError

from src.categorizer import TransactionCategorizer, normalize_description, parse_transaction_date
from src.feature_engineering import compute_features
from src.schemas import (
    AdverseActionReport,
    Direction,
    FeatureSummary,
    ModelScore,
    TransactionCategory,
    Transaction,
    TransactionNormalized,
    TransactionStatus,
)


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_txn(
    *,
    days_ago: int = 5,
    amount: float = -50.0,
    description: str = "GROCERY STORE",
    category: TransactionCategory = TransactionCategory.GROCERIES,
    mcc: int | None = 5411,
    balance_after: float | None = 1000.0,
    account_id: str = "acc_test",
) -> TransactionNormalized:
    return TransactionNormalized(
        transaction_id=f"txn_{days_ago}_{amount}_{description[:10]}",
        account_id=account_id,
        transaction_date=date(2026, 10, 15) - timedelta(days=days_ago),
        description=description,
        clean_description=normalize_description(description),
        amount=amount,
        direction=Direction.CREDIT if amount >= 0 else Direction.DEBIT,
        status=TransactionStatus.POSTED,
        category=category,
        mcc=mcc,
        balance_after=balance_after,
        currency="INR",
        is_risk_mcc=mcc in (7995, 7996) if mcc else False,
    )


def default_features(**overrides) -> FeatureSummary:
    """Baseline FeatureSummary with overrides."""
    base = dict(
        total_income_30d=3000.0,
        total_expense_30d=2400.0,
        total_income_60d=6000.0,
        total_expense_60d=4800.0,
        total_income_90d=9000.0,
        total_expense_90d=7200.0,
        avg_daily_balance_30d=1500.0,
        min_balance_30d=800.0,
        n_transactions_30d=40,
        n_income_days_30d=4,
        income_volatility_30d=0.25,
        expense_ratio_30d=0.80,
        net_cash_flow_90d=1800.0,
        n_gambling_txns_90d=0,
        gambling_amount_90d=0.0,
        n_cash_advance_txns_90d=0,
        overdraft_count_30d=0,
        n_unique_merchants_90d=15,
    )
    base.update(overrides)
    return FeatureSummary(**base)


# ═══════════════════════════════════════════════════════════════════════════
# Feature engineering tests
# ═══════════════════════════════════════════════════════════════════════════

class TestFeatureEngineering:
    def test_empty_transactions_produces_zero_features(self):
        feats = compute_features([])
        assert feats.total_income_30d == 0.0
        assert feats.income_volatility_30d == 1.0  # conservative default
        assert feats.expense_ratio_30d == 5.0      # stress signal

    def test_income_and_expense_aggregation_30d(self):
        txns = [
            make_txn(days_ago=5, amount=3000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=6, amount=-500.0, description="RENT", category=TransactionCategory.RENT),
            make_txn(days_ago=7, amount=-100.0, description="GROCERY STORE"),
            make_txn(days_ago=8, amount=-50.0, description="SHELL GAS", category=TransactionCategory.TRANSPORT),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.total_income_30d == 3000.0
        assert feats.total_expense_30d == 650.0
        assert feats.n_transactions_30d == 4

    def test_expense_ratio_calculation(self):
        txns = [
            make_txn(days_ago=5, amount=1000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=6, amount=-800.0, description="GROCERY STORE"),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.expense_ratio_30d == pytest.approx(0.80)

    def test_expense_ratio_no_income(self):
        txns = [make_txn(days_ago=5, amount=-100.0)]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.expense_ratio_30d == 5.0

    def test_gambling_detection_90d(self):
        txns = [
            make_txn(days_ago=10, amount=2000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=15, amount=-300.0, description="CASINO RESORT",
                     category=TransactionCategory.GAMBLING, mcc=1221),
            make_txn(days_ago=20, amount=-150.0, description="OFF-TRACK BETTING",
                     category=TransactionCategory.GAMBLING, mcc=7995),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.n_gambling_txns_90d == 2
        assert feats.gambling_amount_90d == 450.0

    def test_window_90d_excludes_older_transactions(self):
        txns = [
            make_txn(days_ago=95, amount=5000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=10, amount=2000.0, description="PAYROLL", category=TransactionCategory.SALARY),
        ]
        # Reference date Oct 15; 95 days ago is mid-July — outside 90d window
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.total_income_90d == 2000.0

    def test_income_volatility_stable_salary(self):
        # Two income days with similar amounts → low CV
        txns = [
            make_txn(days_ago=5, amount=3000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=12, amount=3100.0, description="PAYROLL", category=TransactionCategory.SALARY),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.income_volatility_30d < 0.1

    def test_income_volatility_irregular(self):
        txns = [
            make_txn(days_ago=5, amount=500.0, description="FREELANCE LT", category=TransactionCategory.INCOME),
            make_txn(days_ago=12, amount=5000.0, description="FREELANCE LT", category=TransactionCategory.INCOME),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.income_volatility_30d > 0.5

    def test_min_balance_and_avg_balance(self):
        txns = [
            make_txn(days_ago=5, amount=-100.0, balance_after=500.0),
            make_txn(days_ago=6, amount=-100.0, balance_after=200.0),
            make_txn(days_ago=7, amount=-100.0, balance_after=900.0),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.min_balance_30d == 200.0
        assert feats.avg_daily_balance_30d == pytest.approx((500 + 200 + 900) / 3)

    def test_overdraft_count(self):
        txns = [
            make_txn(days_ago=5, amount=-100.0, balance_after=-50.0),
            make_txn(days_ago=6, amount=-100.0, balance_after=200.0),
            make_txn(days_ago=7, amount=-100.0, balance_after=-25.0),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.overdraft_count_30d == 2


# ═══════════════════════════════════════════════════════════════════════════
# Categorizer tests
# ═══════════════════════════════════════════════════════════════════════════

class TestCategorizer:
    def test_normalize_description(self):
        assert normalize_description("pos purchase shell gas #482") == "SHELL GAS"
        assert normalize_description("  GROCERY STORE #123  ") == "GROCERY STORE"

    def test_mcc_based_categorization(self):
        cat = TransactionCategorizer()
        assert cat.categorize("ANYTHING", mcc=5411) == TransactionCategory.GROCERIES
        assert cat.categorize("ANYTHING", mcc=7995) == TransactionCategory.GAMBLING
        assert cat.categorize("ANYTHING", mcc=6513) == TransactionCategory.RENT
        # Real ISO 18245 codes: 5541 is a fuel station, 7011 is a hotel.
        assert cat.categorize("ANYTHING", mcc=5541) == TransactionCategory.TRANSPORT
        assert cat.categorize("HOTEL", mcc=7011) != TransactionCategory.RENT

    def test_credit_ignores_mcc(self):
        from src.categorizer import normalize_transactions
        cat = TransactionCategorizer()
        out = normalize_transactions([{
            "transaction_id": "c1", "account_id": "a", "raw_date": "2026-10-01",
            "description": "PAYROLL ACME CORP", "amount": 3000.0,
            "direction": "credit", "mcc": 5541, "balance_after": 3000.0,
        }], cat)
        assert out[0].category == TransactionCategory.SALARY

    def test_keyword_categorization(self):
        cat = TransactionCategorizer()
        assert cat.categorize("CASINO RESORT LAS VEGAS") == TransactionCategory.GAMBLING
        assert cat.categorize("SHELL GAS STATION") == TransactionCategory.TRANSPORT
        assert cat.categorize("ELECTRIC COMPANY") == TransactionCategory.UTILITIES

    def test_unknown_returns_other(self):
        cat = TransactionCategorizer()
        # No MCC, no keyword match, no trained model → OTHER
        result = cat.categorize("XYZ INDUSTRIAL SUPPLY CO")
        assert result == TransactionCategory.OTHER


# ═══════════════════════════════════════════════════════════════════════════
# Adverse action determinism & mapping tests
# ═══════════════════════════════════════════════════════════════════════════

class TestAdverseAction:
    def test_deterministic_same_input_same_output(self):
        feats = default_features(
            expense_ratio_30d=0.95,
            income_volatility_30d=0.60,
            n_gambling_txns_90d=3,
            gambling_amount_90d=900.0,
        )
        shap_vals = {
            "expense_ratio_30d": 0.35,
            "income_volatility_30d": 0.22,
            "gambling_amount_90d": 0.18,
            "total_income_30d": -0.05,
        }
        reasons1 = map_shap_to_reasons(shap_vals, feats)
        reasons2 = map_shap_to_reasons(shap_vals, feats)
        assert [r.key for r in reasons1] == [r.key for r in reasons2]
        assert [r.ecoa_code for r in reasons1] == [r.ecoa_code for r in reasons2]

    def test_reason_ordering_by_shap(self):
        feats = default_features(
            expense_ratio_30d=0.90,
            income_volatility_30d=0.80,
            gambling_amount_90d=500.0,
            n_gambling_txns_90d=2,
        )
        shap_vals = {
            "gambling_amount_90d": 0.50,   # highest
            "income_volatility_30d": 0.30,
            "expense_ratio_30d": 0.10,
        }
        reasons = map_shap_to_reasons(shap_vals, feats, max_reasons=4)
        assert reasons[0].key == "gambling"
        assert reasons[1].key == "income_volatility"
        assert reasons[2].key == "expense_ratio"

    def test_no_spurious_reason_for_benign_value(self):
        """A strong positive SHAP on a feature whose actual value is
        benign should NOT trigger an adverse reason."""
        feats = default_features(
            expense_ratio_30d=0.30,  # benign — well below 0.80 trigger
            income_volatility_30d=0.20,
        )
        shap_vals = {"expense_ratio_30d": 0.40}  # high SHAP but benign value
        reasons = map_shap_to_reasons(shap_vals, feats)
        keys = [r.key for r in reasons]
        # expense_ratio reason should NOT appear since 0.30 < 0.80
        assert "expense_ratio" not in keys

    def test_max_four_reasons(self):
        feats = default_features(
            expense_ratio_30d=0.95,
            income_volatility_30d=0.80,
            n_gambling_txns_90d=5,
            gambling_amount_90d=2000.0,
            net_cash_flow_90d=-500.0,
            overdraft_count_30d=3,
            min_balance_30d=10.0,
        )
        shap_vals = {
            "expense_ratio_30d": 0.30,
            "income_volatility_30d": 0.25,
            "gambling_amount_90d": 0.20,
            "net_cash_flow_90d": 0.15,
            "overdraft_count_30d": 0.10,
            "min_balance_30d": 0.05,
        }
        reasons = map_shap_to_reasons(shap_vals, feats, max_reasons=4)
        assert len(reasons) <= 4

    def test_build_report_structure(self):
        feats = default_features(expense_ratio_30d=0.95)
        score = ModelScore(
            probability_of_default=0.82,
            credit_score=410,
            risk_tier="high",
            monotonic_violation_check=True,
        )
        shap_vals = {"expense_ratio_30d": 0.40, "total_income_30d": -0.10}
        report = build_adverse_action_report(
            borrower_id="b123",
            account_id="acc_123",
            application_date=date(2026, 10, 15),
            score=score,
            features=feats,
            shap_values=shap_vals,
        )
        assert isinstance(report, AdverseActionReport)
        assert report.decision == "denied"
        assert report.credit_score == 410
        assert report.primary_reason != ""
        assert len(report.ecoa_reason_codes) >= 1
        assert len(report.rbi_reason_codes) >= 1
        assert "declined" in report.explanation_summary.lower()

    def test_empty_shap_fallback(self):
        feats = default_features(expense_ratio_30d=0.95, n_gambling_txns_90d=2, gambling_amount_90d=300.0)
        reasons = map_shap_to_reasons({}, feats)
        assert len(reasons) >= 1
        keys = [r.key for r in reasons]
        assert "expense_ratio" in keys or "gambling" in keys

    def test_shap_dict_to_explainable(self):
        feats = default_features(expense_ratio_30d=0.95)
        shap_vals = {"expense_ratio_30d": 0.35, "total_income_30d": -0.12}
        explanations = shap_dict_to_explainable(shap_vals, feats)
        assert len(explanations) == 2
        # Sorted by absolute SHAP desc
        assert explanations[0].feature == "expense_ratio_30d"
        assert explanations[0].direction == "positive"
        assert explanations[0].ecoa_reason_code == "36"
        assert explanations[1].direction == "negative"


# ═══════════════════════════════════════════════════════════════════════════
# Integration: end-to-end adverse action with default_features
# ═══════════════════════════════════════════════════════════════════════════

class TestIntegration:
    def test_benign_borrower_no_adverse_reasons(self):
        """A healthy borrower should produce zero or very few adverse reasons."""
        feats = default_features(
            expense_ratio_30d=0.50,
            income_volatility_30d=0.15,
            total_income_30d=5000.0,
            net_cash_flow_90d=3000.0,
            min_balance_30d=2000.0,
        )
        shap_vals = {
            "expense_ratio_30d": -0.10,
            "income_volatility_30d": -0.05,
            "total_income_30d": -0.20,
        }
        reasons = map_shap_to_reasons(shap_vals, feats)
        # All SHAP values negative + no triggers → minimal reasons
        assert len(reasons) == 0

    def test_stressed_borrower_multiple_reasons(self):
        feats = default_features(
            expense_ratio_30d=1.20,
            income_volatility_30d=0.90,
            total_income_30d=800.0,
            net_cash_flow_90d=-1200.0,
            min_balance_30d=5.0,
            n_gambling_txns_90d=8,
            gambling_amount_90d=2500.0,
            overdraft_count_30d=4,
        )
        shap_vals = {
            "expense_ratio_30d": 0.40,
            "gambling_amount_90d": 0.35,
            "income_volatility_30d": 0.25,
            "net_cash_flow_90d": 0.20,
        }
        reasons = map_shap_to_reasons(shap_vals, feats)
        assert len(reasons) >= 3
        keys = [r.key for r in reasons]
        assert "expense_ratio" in keys
        assert "gambling" in keys


# ═══════════════════════════════════════════════════════════════════════════
# Regression tests for review findings
# ═══════════════════════════════════════════════════════════════════════════

class TestDateParsing:
    def test_ambiguous_slash_date_is_day_first(self):
        # DD/MM convention (default): 05/06/2026 = 5 June, not 6 May
        assert parse_transaction_date("05/06/2026") == date(2026, 6, 5)

    def test_unambiguous_us_date_still_parses(self):
        # Day 15 cannot be a month, so this must be MM/DD
        assert parse_transaction_date("06/15/2026") == date(2026, 6, 15)

    def test_indian_date_with_day_over_12_accepted_by_schema(self):
        txn = Transaction(
            transaction_id="x1", account_id="a1", raw_date="15/06/2026",
            description="PAYROLL", amount=100.0, direction="credit",
        )
        assert txn.raw_date == "15/06/2026"


class TestCategorizerFalsePositives:
    def test_barber_is_not_dining(self):
        cat = TransactionCategorizer()
        assert cat.categorize("BARBER SHOP #12") == TransactionCategory.OTHER

    def test_current_account_is_not_rent(self):
        cat = TransactionCategorizer()
        assert cat.categorize("CURRENT ACCOUNT FEE") == TransactionCategory.OTHER


class TestVolatilityAndBalanceEdges:
    def test_single_monthly_payday_is_not_max_volatility(self):
        txns = [
            make_txn(days_ago=3, amount=3000.0, description="PAYROLL", category=TransactionCategory.SALARY),
            make_txn(days_ago=4, amount=-200.0),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.income_volatility_30d == 0.0

    def test_no_income_is_max_volatility(self):
        txns = [make_txn(days_ago=3, amount=-200.0)]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.income_volatility_30d == 1.0

    def test_avg_daily_balance_uses_last_balance_per_day(self):
        txns = [
            make_txn(days_ago=5, amount=-100.0, balance_after=100.0),
            make_txn(days_ago=5, amount=-50.0, balance_after=300.0),   # same day, later
            make_txn(days_ago=4, amount=-100.0, balance_after=500.0),
        ]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        # Daily lasts are 300 (Oct 10) and 500 (Oct 11) -> mean 400,
        # not the per-transaction mean of 300.
        assert feats.avg_daily_balance_30d == pytest.approx(400.0)
        assert feats.balance_data_available_30d == 1

    def test_missing_balances_flagged_unavailable(self):
        txns = [make_txn(days_ago=3, amount=-100.0, balance_after=None)]
        feats = compute_features(txns, reference_date=date(2026, 10, 15))
        assert feats.balance_data_available_30d == 0


class TestAdverseActionRegressions:
    def test_missing_balance_data_gives_no_low_balance_reason(self):
        feats = default_features(balance_data_available_30d=0, min_balance_30d=0.0)
        reasons = map_shap_to_reasons({}, feats)
        assert "low_min_balance" not in [r.key for r in reasons]

    def test_reason_codes_are_deduplicated(self):
        feats = default_features(
            min_balance_30d=10.0,               # low_min_balance (39 / DLG-04)
            n_cash_advance_txns_90d=2,          # cash_advance   (34 / DLG-03)
            expense_ratio_30d=0.95,             # expense_ratio  (36 / DLG-01)
            net_cash_flow_90d=-100.0,           # negative_cf    (38 / DLG-01)
            total_income_30d=500.0,             # insuff. income (31 / DLG-01)
        )
        report = build_adverse_action_report(
            borrower_id="b1", account_id="a1", application_date=date(2026, 10, 15),
            score=ModelScore(probability_of_default=0.9, credit_score=355,
                             risk_tier="high", monotonic_violation_check=True),
            features=feats, shap_values={},
        )
        assert len(report.ecoa_reason_codes) == len(set(report.ecoa_reason_codes))
        assert len(report.rbi_reason_codes) == len(set(report.rbi_reason_codes))
        assert report.rbi_reason_codes.count("DLG-01") == 1

    def test_affordability_reason_triggers_on_emi_ratio(self):
        feats = default_features(emi_to_income_ratio=0.9)
        reasons = map_shap_to_reasons({}, feats)
        assert "affordability" in [r.key for r in reasons]

    def test_denied_without_triggers_uses_generic_reason(self):
        feats = default_features()  # nothing triggered
        report = build_adverse_action_report(
            borrower_id="b1", account_id="a1", application_date=date(2026, 10, 15),
            score=ModelScore(probability_of_default=0.9, credit_score=355,
                             risk_tier="high", monotonic_violation_check=True),
            features=feats, shap_values={"total_income_30d": 0.5},
        )
        assert report.ecoa_reason_codes == ["42"]
        assert "overall cash-flow profile" in report.primary_reason


class TestSchemaEdgeCases:
    def test_zero_amount_rejected(self):
        with pytest.raises(ValidationError):
            Transaction(
                transaction_id="x1", account_id="a1", raw_date="2026-10-01",
                description="PAYROLL", amount=0.0, direction="credit",
            )


# ═══════════════════════════════════════════════════════════════════════════
# API integration (skipped until the model has been trained)
# ═══════════════════════════════════════════════════════════════════════════

from pathlib import Path as _Path

_MODEL_PATH = _Path(__file__).resolve().parent.parent / "models" / "xgboost_model.joblib"


@pytest.mark.skipif(not _MODEL_PATH.exists(), reason="model not trained yet")
class TestAPI:
    def _good_payload(self, loan_amount, days=90):
        """Salaried borrower: two paychecks a month, modest spending."""
        from datetime import date as _date, timedelta as _td
        end = _date(2026, 12, 31)
        rows, bal = [], 3000.0
        for d in range(days, -1, -1):
            day = end - _td(days=d)
            if day.day in (1, 15):
                rows.append((day, 2500.0, "PAYROLL ACME CORP", None))
            if d % 2 == 0:
                rows.append((day, -90.0, "GROCERY STORE #123", 5411))
            if day.day == 3:
                rows.append((day, -1200.0, "APARTMENT RENT", 6513))
        txns = []
        for i, (day, amt, desc, mcc) in enumerate(rows):
            bal += amt
            txns.append({
                "transaction_id": f"g{i}", "account_id": "acc_good",
                "raw_date": day.isoformat(), "description": desc, "amount": amt,
                "direction": "credit" if amt >= 0 else "debit",
                "mcc": mcc, "balance_after": round(bal, 2),
            })
        return {"borrower_id": "b_good", "account_id": "acc_good",
                "loan_amount_requested": loan_amount, "loan_term_months": 12,
                "transactions": txns}

    def test_health_and_affordability_gate(self):
        from fastapi.testclient import TestClient
        from src.api import app
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["model_loaded"] is True
            # Same borrower, affordable loan -> not affordability-denied
            ok = client.post("/underwrite", json=self._good_payload(20_000)).json()
            assert ok["decision"] in {"approved", "manual_review"}
            assert ok["metadata"]["emi_to_income_ratio"] < 0.75
            assert ok["metadata"]["insufficient_data_reasons"] == []
            assert len(ok["categorized_transactions"]) == len(self._good_payload(1)["transactions"])
            # Same borrower, absurd loan -> affordability gate denies (41)
            huge = client.post("/underwrite", json=self._good_payload(5_000_000)).json()
            assert huge["decision"] == "denied"
            assert huge["metadata"]["affordability_gate_applied"] is True
            assert "41" in huge["adverse_action"]["ecoa_reason_codes"]

    def test_thin_file_returns_insufficient_data(self):
        from fastapi.testclient import TestClient
        from src.api import app
        with TestClient(app) as client:
            thin = client.post("/underwrite", json=self._good_payload(10_000, days=20)).json()
            assert thin["decision"] == "insufficient_data"
            assert thin["adverse_action"] is None
            assert any("days of transaction history" in r
                       for r in thin["metadata"]["insufficient_data_reasons"])

    def test_score_endpoint_matches_underwrite(self):
        from fastapi.testclient import TestClient
        from src.api import app
        with TestClient(app) as client:
            full = client.post("/underwrite", json=self._good_payload(20_000)).json()
            feats = {k: v for k, v in full["features"].items() if k != "emi_to_income_ratio"}
            what_if = client.post("/score", json={
                "features": feats, "loan_amount_requested": 20_000, "loan_term_months": 12,
                "history_days": full["metadata"]["history_days"],
                "n_transactions_90d": full["metadata"]["n_transactions_90d"],
            }).json()
            assert what_if["decision"] == full["decision"]
            assert what_if["score"] == full["score"]
            # Worsening the expense ratio must not lower P(default)
            worse = dict(feats, expense_ratio_30d=feats["expense_ratio_30d"] + 1.0)
            worse_resp = client.post("/score", json={
                "features": worse, "loan_amount_requested": 20_000,
            }).json()
            assert (worse_resp["score"]["probability_of_default"]
                    >= what_if["score"]["probability_of_default"])

    def test_model_card(self):
        from fastapi.testclient import TestClient
        from src.api import app
        with TestClient(app) as client:
            card = client.get("/model-card").json()
            for key in ("auc", "ks", "brier_calibrated", "baseline_logreg_auc"):
                assert key in card["metrics"]
            assert "feature_stats" in card and "calibration_curve" in card
