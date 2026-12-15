"""
Deterministic SHAP-to-ECOA/RBI reason code mapper.

Regulatory basis
----------------
- **US ECOA / Regulation B (12 CFR 1002.9)**: When credit is denied,
  the creditor must provide a statement of specific reasons for the
  adverse action. The reasons must reflect the *principal* factors
  that led to the decision.
- **India RBI Digital Lending Guidelines (2022)**: The guidelines focus
  on transparency to borrowers (the Key Fact Statement covers the terms
  of a sanctioned loan). This engine gives declined applicants a
  plain-language explanation as a transparency practice; that is a
  design choice, not a specific RBI reason-code requirement.

Design principles
-----------------
1. **Deterministic**: Same SHAP values + same features → same codes.
   No randomness, no LLM paraphrasing.
2. **Principal-factor ordering**: Reasons are ranked by strongest
   positive SHAP contribution, capped at 4 (per Reg B guidance).
3. **Threshold-aware**: A feature only becomes an adverse reason
   if its actual value is in the "adverse" region (e.g. expense_ratio
   > 0.8). A negative SHAP from a benign feature value never
   triggers a spurious reason.
4. **Dual-coding**: Each reason maps to an internal US-style code and
   an internal India disclosure category, plus the plain-language text
   that the notice is actually required to contain.

What the regulations actually require
-------------------------------------
- Reg B requires a *statement of specific reasons* in plain language
  (§1002.9(b)(2)); it does not define numeric reason codes. The sample
  notices in Appendix C list reasons as text. The numeric codes below are
  this engine's own internal identifiers, used for audit logs and
  reporting. They are not issued by any regulator.
- The RBI Digital Lending Directions do not publish reason codes either.
  The "DLG-xx" codes below are internal categories that group reasons
  for the borrower-facing rejection disclosure. They are not RBI codes.

  Internal cash-flow reason codes (numbered from 31 to sit after the
  01–30 bureau-style range lenders commonly use):
    31 — Cash flow is insufficient to support proposed obligation
    32 — Income stability is insufficient
    33 — Recent gambling or high-risk merchant activity detected
    34 — Recent cash-advance activity detected
    35 — Recent overdraft activity detected
    36 — Expense ratio exceeds sustainable level
    37 — Insufficient transaction history
    38 — Net cash flow negative over review period
    39 — Liquidity buffer inadequate (low minimum balance)
    40 — No recent income credits identified
    41 — Proposed loan payment exceeds affordable limit
    42 — Overall cash-flow profile indicates elevated repayment risk

  Internal disclosure categories for India (NOT issued by RBI):
    DLG-01 — Debt-service capacity insufficient
    DLG-02 — Income regularity inadequate
    DLG-03 — High-risk transaction pattern detected
    DLG-04 — Liquidity buffer inadequate
    DLG-05 — Adverse behavioural spending pattern
    DLG-06 — Excessive leverage indicators
    DLG-07 — Insufficient banking history
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone

from .schemas import (
    AdverseActionReport,
    ExplainableFeature,
    FeatureSummary,
    ModelScore,
)


# ---------------------------------------------------------------------------
# Reason code definitions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReasonCode:
    """One adverse-action reason with dual-regulatory codes."""

    key: str                    # internal feature key
    ecoa_code: str
    rbi_code: str
    plain_text: str             # human-readable description
    feature_name: str           # feature in FeatureSummary
    trigger_fn: callable        # fn(features) -> bool
    severity_hint: str = "high"

    def is_triggered(self, features: FeatureSummary) -> bool:
        return self.trigger_fn(features)


# Threshold-based triggers — a reason only fires if the underlying
# feature value is in the adverse region.
REASON_REGISTRY: list[ReasonCode] = [
    ReasonCode(
        key="expense_ratio",
        ecoa_code="36",
        rbi_code="DLG-01",
        plain_text=(
            "Your recent expenses represent a high proportion of your "
            "income, leaving insufficient cash flow to service a loan."
        ),
        feature_name="expense_ratio_30d",
        trigger_fn=lambda f: f.expense_ratio_30d > 0.80,
        severity_hint="critical",
    ),
    ReasonCode(
        key="gambling",
        ecoa_code="33",
        rbi_code="DLG-03",
        plain_text=(
            "We detected recent gambling-related merchant transactions, "
            "which indicate elevated financial risk."
        ),
        feature_name="gambling_amount_90d",
        trigger_fn=lambda f: f.n_gambling_txns_90d > 0,
        severity_hint="critical",
    ),
    ReasonCode(
        key="income_volatility",
        ecoa_code="32",
        rbi_code="DLG-02",
        plain_text=(
            "Your income shows significant variability over the review "
            "period, making it difficult to assess repayment capacity."
        ),
        feature_name="income_volatility_30d",
        trigger_fn=lambda f: f.income_volatility_30d > 0.40,
        severity_hint="high",
    ),
    ReasonCode(
        key="insufficient_income",
        ecoa_code="31",
        rbi_code="DLG-01",
        plain_text=(
            "Your verified income over the review period is insufficient "
            "to support the requested loan amount."
        ),
        feature_name="total_income_30d",
        trigger_fn=lambda f: f.total_income_30d < 1000,
        severity_hint="high",
    ),
    ReasonCode(
        key="negative_cash_flow",
        ecoa_code="38",
        rbi_code="DLG-01",
        plain_text=(
            "Your net cash flow over the past 90 days is negative, "
            "indicating outgoings exceed incomings."
        ),
        feature_name="net_cash_flow_90d",
        trigger_fn=lambda f: f.net_cash_flow_90d < 0,
        severity_hint="critical",
    ),
    ReasonCode(
        key="low_min_balance",
        ecoa_code="39",
        rbi_code="DLG-04",
        plain_text=(
            "Your account balance fell to very low levels during the "
            "review period, indicating a limited liquidity buffer."
        ),
        feature_name="min_balance_30d",
        # Only fire when balance data was actually supplied; missing
        # balances default to 0.0 and must not become a false reason.
        trigger_fn=lambda f: f.balance_data_available_30d == 1 and f.min_balance_30d < 100,
        severity_hint="high",
    ),
    ReasonCode(
        key="overdraft",
        ecoa_code="35",
        rbi_code="DLG-04",
        plain_text=(
            "We observed recent overdraft activity on your account, "
            "which is a negative credit signal."
        ),
        feature_name="overdraft_count_30d",
        trigger_fn=lambda f: f.overdraft_count_30d > 0,
        severity_hint="high",
    ),
    ReasonCode(
        key="cash_advance",
        ecoa_code="34",
        rbi_code="DLG-03",
        plain_text=(
            "We detected recent cash-advance transactions, which "
            "indicate short-term liquidity stress."
        ),
        feature_name="n_cash_advance_txns_90d",
        trigger_fn=lambda f: f.n_cash_advance_txns_90d > 0,
        severity_hint="high",
    ),
    ReasonCode(
        key="insufficient_history",
        ecoa_code="37",
        rbi_code="DLG-07",
        plain_text=(
            "We do not have sufficient transaction history to assess "
            "your creditworthiness reliably."
        ),
        feature_name="n_transactions_30d",
        trigger_fn=lambda f: f.n_transactions_30d < 10,
        severity_hint="medium",
    ),
    ReasonCode(
        key="no_income_days",
        ecoa_code="40",
        rbi_code="DLG-02",
        plain_text=(
            "No income credits were identified in the recent review "
            "period."
        ),
        feature_name="n_income_days_30d",
        trigger_fn=lambda f: f.n_income_days_30d == 0,
        severity_hint="high",
    ),
    ReasonCode(
        # Set by the api layer from loan_amount_requested / loan_term_months
        # (proposed EMI vs estimated monthly income). Not a model feature.
        key="affordability",
        ecoa_code="41",
        rbi_code="DLG-01",
        plain_text=(
            "The proposed loan payment is too large relative to your "
            "verified monthly income."
        ),
        feature_name="emi_to_income_ratio",
        trigger_fn=lambda f: f.emi_to_income_ratio > 0.75,
        severity_hint="critical",
    ),
    ReasonCode(
        # Never threshold-triggered; used only when a denial has no
        # specific triggered reason, so the notice never asserts a
        # factor that is not true of this applicant.
        key="overall_risk",
        ecoa_code="42",
        rbi_code="DLG-06",
        plain_text=(
            "Your overall cash-flow profile indicates elevated "
            "repayment risk based on the information available."
        ),
        feature_name="net_cash_flow_90d",
        trigger_fn=lambda f: False,
        severity_hint="medium",
    ),
]

_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Feature → primary reason key (for SHAP mapping)
FEATURE_TO_REASON: dict[str, str] = {
    "expense_ratio_30d": "expense_ratio",
    "income_volatility_30d": "income_volatility",
    "total_income_30d": "insufficient_income",
    "net_cash_flow_90d": "negative_cash_flow",
    "min_balance_30d": "low_min_balance",
    "gambling_amount_90d": "gambling",
    "n_gambling_txns_90d": "gambling",
    "n_cash_advance_txns_90d": "cash_advance",
    "overdraft_count_30d": "overdraft",
    "n_transactions_30d": "insufficient_history",
    "n_income_days_30d": "no_income_days",
    "total_expense_30d": "expense_ratio",
    "avg_daily_balance_30d": "low_min_balance",
    "emi_to_income_ratio": "affordability",
}

REASON_BY_KEY: dict[str, ReasonCode] = {r.key: r for r in REASON_REGISTRY}


# ---------------------------------------------------------------------------
# Mapper
# ---------------------------------------------------------------------------
def map_shap_to_reasons(
    shap_values: dict[str, float],
    features: FeatureSummary,
    max_reasons: int = 4,
) -> list[ReasonCode]:
    """
    Map SHAP contributions to the top adverse-action reasons.

    Algorithm
    ---------
    1. Rank features by descending (positive) SHAP value — features
       that increased the probability of default most.
    2. For each feature in rank order, check if its mapped reason
       is triggered by the actual feature value.
    3. Collect up to ``max_reasons`` distinct reasons.
    4. Remaining slots are filled with other triggered reasons,
       ordered by severity (critical > high > medium), registry order
       breaking ties.

    Deterministic: tie-breaking uses feature-name lexicographic order.
    """
    if not shap_values:
        # No SHAP — fall back to threshold triggers, severity-ordered
        triggered = [r for r in REASON_REGISTRY if r.is_triggered(features)]
        triggered.sort(key=lambda r: _SEVERITY_RANK.get(r.severity_hint, 3))
        return triggered[:max_reasons]

    # Rank by SHAP desc, then feature name for determinism
    ranked = sorted(shap_values.items(), key=lambda kv: (-kv[1], kv[0]))

    reasons: list[ReasonCode] = []
    seen_keys: set[str] = set()

    for feature_name, shap_val in ranked:
        if shap_val <= 0:
            continue
        reason_key = FEATURE_TO_REASON.get(feature_name)
        if reason_key is None or reason_key in seen_keys:
            continue
        reason = REASON_BY_KEY[reason_key]
        if reason.is_triggered(features):
            reasons.append(reason)
            seen_keys.add(reason_key)
        if len(reasons) >= max_reasons:
            break

    # Fallback: if SHAP didn't produce enough, fill with remaining
    # triggered reasons, severity-ordered (registry order breaks ties).
    if len(reasons) < max_reasons:
        fill_order = sorted(
            REASON_REGISTRY, key=lambda r: _SEVERITY_RANK.get(r.severity_hint, 3)
        )
        for r in fill_order:
            if r.key not in seen_keys and r.is_triggered(features):
                reasons.append(r)
                seen_keys.add(r.key)
            if len(reasons) >= max_reasons:
                break

    return reasons


def build_adverse_action_report(
    *,
    borrower_id: str,
    account_id: str,
    application_date: date,
    score: ModelScore,
    features: FeatureSummary,
    shap_values: dict[str, float],
    decision: str = "denied",
) -> AdverseActionReport:
    """
    Build a complete AdverseActionReport from a denied decision.

    The report is always generated on denial, per ECOA Reg B
    §1002.9(a)(2) and RBI DLG requirements.
    """
    reasons = map_shap_to_reasons(shap_values, features, max_reasons=4)

    if not reasons:
        # Edge case: denied but no specific reason triggered. Use a
        # generic overall-profile reason rather than asserting a
        # factor that is not true of this applicant.
        reasons = [REASON_BY_KEY["overall_risk"]]

    primary = reasons[0]
    secondary = reasons[1:]

    # Several distinct reasons can share a regulatory code (e.g. three
    # separate capacity reasons all map to DLG-01). The plain-language
    # reasons stay distinct; the code lists are de-duplicated.
    ecoa_codes = list(dict.fromkeys(r.ecoa_code for r in reasons))
    rbi_codes = list(dict.fromkeys(r.rbi_code for r in reasons))

    explanation_parts = [
        f"Your application was declined. The principal reason was: {primary.plain_text}"
    ]
    for s in secondary:
        explanation_parts.append(f"Additional factor: {s.plain_text}")
    explanation_parts.append(
        f"Your credit score was {score.credit_score} (300–850 scale). "
        f"The estimated probability of default was {score.probability_of_default:.0%}."
    )

    return AdverseActionReport(
        borrower_id=borrower_id,
        account_id=account_id,
        application_date=application_date,
        decision=decision,
        credit_score=score.credit_score,
        probability_of_default=score.probability_of_default,
        primary_reason=primary.plain_text,
        secondary_reasons=[s.plain_text for s in secondary],
        ecoa_reason_codes=ecoa_codes,
        rbi_reason_codes=rbi_codes,
        explanation_summary=" ".join(explanation_parts),
        generated_at=datetime.now(timezone.utc),
    )


def shap_dict_to_explainable(
    shap_values: dict[str, float],
    features: FeatureSummary,
) -> list[ExplainableFeature]:
    """Convert raw SHAP dict into API-friendly ExplainableFeature list."""
    result: list[ExplainableFeature] = []
    for feature_name, shap_val in sorted(shap_values.items(), key=lambda kv: -abs(kv[1])):
        direction = "positive" if shap_val > 0.001 else (
            "negative" if shap_val < -0.001 else "neutral"
        )
        reason_key = FEATURE_TO_REASON.get(feature_name)
        ecoa = None
        rbi = None
        desc = f"SHAP contribution: {shap_val:+.4f}"
        if reason_key and reason_key in REASON_BY_KEY:
            rc = REASON_BY_KEY[reason_key]
            if rc.is_triggered(features):
                ecoa = rc.ecoa_code
                rbi = rc.rbi_code
                desc = rc.plain_text
        result.append(
            ExplainableFeature(
                feature=feature_name,
                direction=direction,
                shap_value=float(shap_val),
                ecoa_reason_code=ecoa,
                rbi_reason_code=rbi,
                description=desc,
            )
        )
    return result