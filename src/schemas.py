"""
Pydantic models for Open Banking / Account Aggregator transaction payloads
and API responses.

These models mirror the shape of bank/Aggregator transaction feeds
and the underwriting engine's request / response contract.
"""

from datetime import date, datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class TransactionCategory(str, Enum):
    """Normalized transaction categories produced by the categorizer."""

    INCOME = "income"
    SALARY = "salary"
    GROCERIES = "groceries"
    DINING = "dining"
    UTILITIES = "utilities"
    TRANSPORT = "transport"
    HEALTH = "health"
    SHOPPING = "shopping"
    RENT = "rent"
    ENTERTAINMENT = "entertainment"
    GAMBLING = "gambling"
    CASH_ADVANCE = "cash_advance"
    OTHER = "other"


class Direction(str, Enum):
    """Money flow direction."""

    CREDIT = "credit"   # money into the account
    DEBIT = "debit"     # money out of the account


class TransactionStatus(str, Enum):
    """Transaction settlement status."""

    POSTED = "posted"
    PENDING = "pending"


class Transaction(BaseModel):
    """
    Raw transaction payload as received from an Open Banking API
    or Account Aggregator consent flow.

    Matches common BAII / AA schemas with date-ish fields
    and optional MCC codes provided by aggregators.
    """

    transaction_id: str = Field(
        ...,
        min_length=1,
        description="Unique transaction identifier provided by the data source.",
    )
    account_id: str = Field(
        ...,
        min_length=1,
        description="Account identifier the transaction belongs to.",
    )
    raw_date: str = Field(
        ...,
        description="Date string as returned by the bank (various formats).",
    )
    transaction_date: Optional[date] = Field(
        None,
        description="Parsed normalized transaction date.",
    )
    description: str = Field(
        ...,
        min_length=1,
        description="Bank-statement merchant descriptor.",
    )
    amount: float = Field(
        ...,
        description="Signed amount (positive for credit, negative for debit).",
    )
    direction: Direction
    status: TransactionStatus = TransactionStatus.POSTED
    mcc: Optional[int] = Field(
        None,
        ge=0,
        le=9999,
        description="Merchant Category Code from the aggregator, if available.",
    )
    balance_after: Optional[float] = Field(
        None,
        description="Account running balance after this transaction, if provided.",
    )
    currency: str = Field(default="INR", min_length=3, max_length=3)

    @field_validator("raw_date")
    @classmethod
    def _validate_raw_date(cls, v: str) -> str:
        """Best-effort validation that raw_date is a parseable date string.

        Slash dates are validated DD/MM first, then MM/DD: an ambiguous
        date like 05/06/2026 is interpreted day-first (the default for
        INR/AA payloads), while 06/15/2026 can only be MM/DD. See
        ``categorizer.parse_transaction_date`` for the same convention —
        keep the two in sync.
        """
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d"):
            try:
                datetime.strptime(v, fmt)
                return v
            except ValueError:
                continue
        raise ValueError(f"raw_date '{v}' is not a recognized date format")

    @model_validator(mode="after")
    def _check_direction_amount_consistency(self) -> "Transaction":
        """Ensure signed amount matches direction semantics where both given."""
        if self.amount == 0:
            raise ValueError("transaction amount must be non-zero")
        if self.direction == Direction.CREDIT and self.amount < 0:
            raise ValueError("credit transaction must have a positive amount")
        if self.direction == Direction.DEBIT and self.amount > 0:
            raise ValueError("debit transaction must have a negative amount")
        return self


class TransactionNormalized(BaseModel):
    """
    Transaction after normalization: date parsed, description cleaned,
    category assigned, raw fields preserved.
    """

    transaction_id: str
    account_id: str
    transaction_date: date
    description: str
    clean_description: str = Field(
        ..., description="Upper-cased, punctuation-stripped descriptor."
    )
    amount: float
    direction: Direction
    status: TransactionStatus
    category: TransactionCategory = TransactionCategory.OTHER
    mcc: Optional[int]
    balance_after: Optional[float]
    currency: str = "INR"
    is_risk_mcc: bool = Field(
        False,
        description="True if MCC maps to a high-risk / gambling category.",
    )


class UnderwriteRequest(BaseModel):
    """
    Request payload for the /underwrite endpoint.

    Borrowers provide consented transaction history; the engine computes
    cash-flow features and returns a credit decision with XAI explanations.
    """

    borrower_id: str = Field(
        ..., min_length=1, description="Unique borrower identifier."
    )
    account_id: str = Field(
        ..., min_length=1, description="Account identifier to underwrite."
    )
    transactions: List[Transaction] = Field(
        ...,
        min_length=1,
        description="Ordered list of consented transactions (oldest first).",
    )
    loan_amount_requested: float = Field(
        ...,
        gt=0,
        description="Requested loan principal in the account currency.",
    )
    loan_term_months: int = Field(
        12,
        ge=1,
        le=60,
        description="Requested loan tenure in months.",
    )
    monthly_income_declared: Optional[float] = Field(
        None,
        gt=0,
        description=(
            "Declared monthly income. Cross-checked against computed "
            "income; a large mismatch is flagged in the response metadata."
        ),
    )
    application_date: Optional[date] = Field(
        None,
        description="Date of application; defaults to latest transaction date.",
    )
    model: Optional[str] = Field(
        None,
        description='Model to score with: "synthetic" (default) or "berka".',
    )

    @model_validator(mode="after")
    def _set_application_date_default(self) -> "UnderwriteRequest":
        if self.application_date is None and self.transactions:
            dates = []
            for t in self.transactions:
                if t.transaction_date is not None:
                    dates.append(t.transaction_date)
                else:
                    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d"):
                        try:
                            dates.append(datetime.strptime(t.raw_date, fmt).date())
                            break
                        except ValueError:
                            continue
            if dates:
                self.application_date = max(dates)
        return self


class FeatureSummary(BaseModel):
    """Aggregate cash-flow features used in model scoring."""

    total_income_30d: float
    total_expense_30d: float
    total_income_60d: float
    total_expense_60d: float
    total_income_90d: float
    total_expense_90d: float
    avg_daily_balance_30d: float
    min_balance_30d: float
    n_transactions_30d: int
    n_income_days_30d: int
    income_volatility_30d: float  # coefficient of variation
    expense_ratio_30d: float  # expense / income
    net_cash_flow_90d: float
    n_gambling_txns_90d: int
    gambling_amount_90d: float
    n_cash_advance_txns_90d: int
    overdraft_count_30d: int
    n_unique_merchants_90d: int
    # Set by the API layer (not the ML feature extractor): 1 when at least
    # one balance_after value was present in the 30d window. Adverse-action
    # balance reasons must not fire on missing data (default 0.0 balances).
    balance_data_available_30d: int = 1
    # Proposed-loan EMI as a fraction of estimated monthly income, set by
    # the API layer from loan_amount_requested / loan_term_months. Used by
    # the affordability gate, not as a model input feature.
    emi_to_income_ratio: float = 0.0


class ModelScore(BaseModel):
    """Raw and calibrated model outputs."""

    probability_of_default: float = Field(..., ge=0.0, le=1.0)
    credit_score: int = Field(..., ge=300, le=850)
    risk_tier: str = Field(..., description="e.g. 'low', 'medium', 'high'")
    monotonic_violation_check: bool = Field(
        ...,
        description=(
            "True when the runtime spot-check found no monotonicity "
            "violation (perturbing expense_ratio_30d upward did not "
            "decrease P(default)). Inconclusive checks report False."
        ),
    )


class ExplainableFeature(BaseModel):
    """One SHAP contribution entry mapped to a human-readable reason."""

    feature: str
    direction: str = Field(..., description="positive | negative | neutral")
    shap_value: float
    ecoa_reason_code: Optional[str] = None
    rbi_reason_code: Optional[str] = None
    description: str


class AdverseActionReport(BaseModel):
    """
    Regulatory adverse action notice payload.

    Generated whenever the application is denied. Includes the
    specific reasons in plain language with ECOA and RBI reason codes.
    """

    borrower_id: str
    account_id: str
    application_date: date
    decision: str = Field(..., description="e.g. 'denied'")
    credit_score: int
    probability_of_default: float
    primary_reason: str
    secondary_reasons: List[str] = Field(default_factory=list)
    ecoa_reason_codes: List[str] = Field(default_factory=list)
    rbi_reason_codes: List[str] = Field(default_factory=list)
    explanation_summary: str = Field(
        ...,
        description="Human-readable explanation of the adverse decision.",
    )
    generated_at: datetime


class CategorizedTransaction(BaseModel):
    """One input transaction with the category the engine assigned."""

    transaction_id: str
    transaction_date: date
    description: str
    amount: float
    category: TransactionCategory
    mcc: Optional[int] = None
    balance_after: Optional[float] = None
    is_risk_mcc: bool = False


class UnderwriteResponse(BaseModel):
    """Full response from the /underwrite endpoint."""

    borrower_id: str
    account_id: str
    # "approved" | "manual_review" | "denied" | "insufficient_data"
    decision: str
    score: ModelScore
    features: FeatureSummary
    explanations: List[ExplainableFeature] = Field(default_factory=list)
    adverse_action: Optional[AdverseActionReport] = None
    categorized_transactions: List[CategorizedTransaction] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    model_config = {
        "json_schema_extra": {
            "example": {
                "borrower_id": "borrower_001",
                "account_id": "acc_001",
                "decision": "denied",
                "score": {
                    "probability_of_default": 0.82,
                    "credit_score": 410,
                    "risk_tier": "high",
                    "monotonic_violation_check": True,
                },
                "features": {
                    "total_income_30d": 2500.0,
                    "total_expense_30d": 2800.0,
                    "expense_ratio_30d": 1.12,
                },
            }
        }
    }


class ScoreFeaturesRequest(BaseModel):
    """
    Score a pre-computed feature vector (what-if analysis).

    Skips transaction parsing and feature engineering, then runs the same
    scoring, affordability, thin-file and adverse-action logic as
    /underwrite.
    """

    features: FeatureSummary
    loan_amount_requested: float = Field(..., gt=0)
    loan_term_months: int = Field(12, ge=1, le=60)
    history_days: Optional[int] = Field(
        None, ge=0,
        description="Days of transaction history behind the features; "
                    "omit to skip the history-length check.",
    )
    n_transactions_90d: Optional[int] = Field(None, ge=0)
    borrower_id: str = "what_if"
    account_id: str = "what_if"
    application_date: Optional[date] = None
    model: Optional[str] = None


class HealthResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loaded: bool
    explainer_loaded: bool
    model_version: str
    models_loaded: List[str] = Field(default_factory=list)