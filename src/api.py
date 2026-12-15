"""
FastAPI microservice exposing `/underwrite` and `/health` endpoints.

The underwriting pipeline:
  1. Normalize & categorize raw transactions (TF-IDF classifier).
  2. Compute 30/60/90-day cash-flow features.
  3. Score with XGBoost (monotonic constraints enforced at training).
  4. Compute SHAP explanations.
  5. If denied, generate a regulatory Adverse Action Report.

Run:
    uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
import pickle
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .adverse_action import build_adverse_action_report, shap_dict_to_explainable
from .categorizer import TransactionCategorizer, normalize_transactions
from .feature_engineering import compute_features, features_to_dict
from .schemas import (
    CategorizedTransaction,
    FeatureSummary,
    HealthResponse,
    ModelScore,
    ScoreFeaturesRequest,
    UnderwriteRequest,
    UnderwriteResponse,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
# Model name → directory. "synthetic" is the default; others load if trained.
MODEL_DIRS = {
    "synthetic": MODELS_DIR,
    "berka": MODELS_DIR / "berka",
}
DEFAULT_MODEL = "synthetic"

MODEL_VERSION = "1.2.0"

# Default decision policy, used when a model's metadata has none. Each
# trained model ships its own policy in training_metadata.json.
#   approve_below / deny_at_or_above: cutoffs on the *calibrated* P(default).
#   min_*: thin-file guardrail. Below this the engine refuses to score
#   rather than decide from a handful of rows. Under Reg B this is a
#   notice of incompleteness (§1002.9(c)), not an adverse-action denial.
DEFAULT_POLICY = {
    "approve_below": 0.35,
    "deny_at_or_above": 0.60,
    "min_history_days": 60,
    "min_transactions_90d": 20,
    "min_transactions_30d": 10,
}

# Affordability gate policy (post-model, deterministic): the proposed
# loan's equated monthly instalment (EMI) is compared with estimated
# monthly income. EMI uses a standard amortising-payment formula at an
# assumed 12% p.a. rate — a policy assumption, documented here and in
# the README, since the request carries no interest rate.
ASSUMED_ANNUAL_RATE = 0.12
EMI_RATIO_MANUAL_REVIEW = 0.50   # above: an approval becomes manual_review
EMI_RATIO_DENY = 0.75            # above: denied regardless of model score

# ── Global model state ──────────────────────────────────────────────────────
@dataclass
class LoadedModel:
    name: str
    model: object
    feature_names: list[str]
    calibrator: object = None
    explainer: object = None
    metadata: dict = field(default_factory=dict)

    @property
    def policy(self) -> dict:
        return {**DEFAULT_POLICY, **self.metadata.get("policy", {})}


_models: dict[str, LoadedModel] = {}
_categorizer: Optional[TransactionCategorizer] = None


def _load_model_dir(name: str, directory: Path) -> Optional[LoadedModel]:
    model_path = directory / "xgboost_model.joblib"
    if not model_path.exists():
        return None
    lm = LoadedModel(
        name=name,
        model=joblib.load(model_path),
        feature_names=_load_feature_names(directory / "feature_names.json"),
    )
    if (directory / "calibrator.joblib").exists():
        lm.calibrator = joblib.load(directory / "calibrator.joblib")
    if (directory / "shap_explainer.pkl").exists():
        with open(directory / "shap_explainer.pkl", "rb") as f:
            lm.explainer = pickle.load(f)
    if (directory / "training_metadata.json").exists():
        with open(directory / "training_metadata.json") as f:
            lm.metadata = json.load(f)
    return lm


def _get_model(name: Optional[str]) -> LoadedModel:
    name = name or DEFAULT_MODEL
    if name not in _models:
        if name in MODEL_DIRS:
            hint = f"python -m src.train_model --dataset {name}"
            raise HTTPException(status_code=503, detail=f"Model {name!r} not loaded. Run `{hint}` first.")
        raise HTTPException(status_code=404, detail=f"Unknown model {name!r}; choose from {sorted(MODEL_DIRS)}.")
    return _models[name]


def _load_feature_names(path: Path) -> list[str]:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return [
        "total_income_30d", "total_expense_30d",
        "total_income_60d", "total_expense_60d",
        "total_income_90d", "total_expense_90d",
        "avg_daily_balance_30d", "min_balance_30d",
        "n_transactions_30d", "n_income_days_30d",
        "income_volatility_30d", "expense_ratio_30d",
        "net_cash_flow_90d", "n_gambling_txns_90d",
        "gambling_amount_90d", "n_cash_advance_txns_90d",
        "overdraft_count_30d", "n_unique_merchants_90d",
    ]


def _score_to_credit_score(prob: float) -> int:
    """Map P(default) → credit score on 300–850 scale (inverted)."""
    score = int(850 - prob * 550)
    return max(300, min(850, score))


def _risk_tier(prob: float) -> str:
    if prob < 0.25:
        return "low"
    if prob < 0.55:
        return "medium"
    return "high"


def _compute_shap_dict(lm: LoadedModel, feature_vector: np.ndarray) -> dict[str, float]:
    """
    Compute SHAP values for a single applicant and return as a dict.
    Falls back to zero contributions if explainer is unavailable.
    """
    _explainer, _feature_names = lm.explainer, lm.feature_names
    if _explainer is None:
        return {name: 0.0 for name in _feature_names}

    try:
        # Prefer the modern Explainer call API (``shap_values`` is
        # deprecated); fall back to it for older SHAP versions.
        try:
            arr = np.array(_explainer(feature_vector).values)
        except Exception:
            arr = np.array(_explainer.shap_values(feature_vector))
        # Normalise the output shapes seen across SHAP versions/classes
        if arr.ndim == 3:
            if arr.shape[1] == len(_feature_names) and arr.shape[2] == 2:
                arr = arr[0, :, 1]          # (samples, features, classes)
            elif arr.shape[0] == 2 and arr.shape[2] == len(_feature_names):
                arr = arr[1]                # (classes, samples, features)
            elif arr.shape[0] == len(_feature_names):
                arr = arr[0]
            else:
                arr = arr.reshape(-1, len(_feature_names))[0]
        elif arr.ndim == 2 and arr.shape[0] > 1:
            arr = arr[-1]  # positive class
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        arr = arr.flatten()
        if len(arr) != len(_feature_names):
            logger.warning(f"SHAP shape mismatch: got {len(arr)}, expected {len(_feature_names)}")
            return {name: 0.0 for name in _feature_names}
        return {name: float(val) for name, val in zip(_feature_names, arr)}
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        return {name: 0.0 for name in _feature_names}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model, explainer, and categorizer at startup."""
    global _categorizer

    for name, directory in MODEL_DIRS.items():
        lm = _load_model_dir(name, directory)
        if lm is None:
            logger.warning(f"[WARN]  Model {name!r} not found in {directory}.")
            continue
        _models[name] = lm
        logger.info(
            f"[OK] Model {name!r} loaded (calibrated={lm.calibrator is not None}, "
            f"explainer={lm.explainer is not None})"
        )

    _categorizer = TransactionCategorizer()
    _categorizer.load_or_train()
    logger.info("[OK] Transaction categorizer ready")

    yield

    # Shutdown cleanup
    _models.clear()
    _categorizer = None
    logger.info("Shutdown complete.")


app = FastAPI(
    title="LedgerLens",
    description="Open Banking / AA cash-flow underwriting with XAI & ECOA/RBI adverse action reporting.",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Liveness + readiness of the default model."""
    default = _models.get(DEFAULT_MODEL)
    return HealthResponse(
        status="ok" if default is not None else "degraded",
        model_loaded=default is not None,
        explainer_loaded=default is not None and default.explainer is not None,
        model_version=MODEL_VERSION,
        models_loaded=sorted(_models),
    )


@app.get("/models")
async def list_models() -> dict:
    """Loaded models with their data source and decision policy."""
    return {
        "default": DEFAULT_MODEL,
        "models": {
            name: {
                "data": lm.metadata.get("data"),
                "policy": lm.policy,
                "auc": lm.metadata.get("metrics", {}).get("auc"),
            }
            for name, lm in _models.items()
        },
    }


@app.get("/model-card")
async def model_card(model: Optional[str] = Query(None)) -> dict:
    """Training metrics, calibration, fairness audit and known limitations."""
    lm = _get_model(model)
    if not lm.metadata:
        raise HTTPException(status_code=503, detail="Training metadata not found.")
    return lm.metadata


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def _shap_base_value(lm: LoadedModel) -> Optional[float]:
    if lm.explainer is None:
        return None
    try:
        return float(np.ravel(lm.explainer.expected_value)[-1])
    except Exception:
        return None


def _predict_pd(lm: LoadedModel, X: np.ndarray) -> tuple[float, float]:
    """Return (raw, calibrated) probability of default for one row."""
    raw = float(lm.model.predict_proba(X)[0, 1])
    if lm.calibrator is None:
        return raw, raw
    return raw, float(np.clip(lm.calibrator.predict([raw])[0], 0.0, 1.0))


def _thin_file_reasons(
    policy: dict,
    features: FeatureSummary,
    history_days: Optional[int],
    n_transactions_90d: Optional[int],
) -> list[str]:
    reasons = []
    min_days = policy["min_history_days"]
    min_90 = policy["min_transactions_90d"]
    min_30 = policy["min_transactions_30d"]
    if history_days is not None and history_days < min_days:
        reasons.append(
            f"Only {history_days} days of transaction history; at least {min_days} are required."
        )
    if n_transactions_90d is not None and n_transactions_90d < min_90:
        reasons.append(
            f"Only {n_transactions_90d} transactions in the last 90 days; "
            f"at least {min_90} are required."
        )
    if features.n_transactions_30d < min_30:
        reasons.append(
            f"Only {features.n_transactions_30d} transactions in the last 30 days; "
            f"at least {min_30} are required."
        )
    return reasons


def _score_and_decide(
    *,
    lm: LoadedModel,
    features: FeatureSummary,
    borrower_id: str,
    account_id: str,
    application_date: date,
    loan_amount_requested: float,
    loan_term_months: int,
    monthly_income_declared: Optional[float] = None,
    history_days: Optional[int] = None,
    n_transactions_90d: Optional[int] = None,
    categorized: Optional[list[CategorizedTransaction]] = None,
    extra_metadata: Optional[dict] = None,
) -> UnderwriteResponse:
    """Shared scoring + decision logic for /underwrite and /score."""
    features = features.model_copy()
    policy = lm.policy
    _feature_names = lm.feature_names

    # ── Affordability inputs (loan size actually enters the decision) ──────
    computed_monthly_income = max(
        features.total_income_30d, features.total_income_90d / 3.0
    )
    estimated_monthly_income = computed_monthly_income or (monthly_income_declared or 0.0)
    r = ASSUMED_ANNUAL_RATE / 12.0
    emi = loan_amount_requested * r / (1.0 - (1.0 + r) ** -loan_term_months)
    emi_ratio = (emi / estimated_monthly_income) if estimated_monthly_income > 0 else float("inf")
    features.emi_to_income_ratio = min(emi_ratio, 9.99)
    declared_variance = None
    if monthly_income_declared and computed_monthly_income > 0:
        declared_variance = (
            abs(monthly_income_declared - computed_monthly_income)
            / computed_monthly_income
        )

    # ── Model scoring ──────────────────────────────────────────────────────
    feature_dict = features_to_dict(features)
    X = np.array([[feature_dict.get(name, 0.0) for name in _feature_names]], dtype=float)

    try:
        prob_raw, prob_default = _predict_pd(lm, X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

    # Monotonicity spot-check: increasing expense_ratio must not decrease
    # P(default). Holds by construction (monotone model + isotonic map).
    monotonic_ok = True
    try:
        idx = _feature_names.index("expense_ratio_30d")
        X_perturbed = X.copy()
        X_perturbed[0, idx] = X[0, idx] + 0.5
        monotonic_ok = _predict_pd(lm, X_perturbed)[1] >= prob_default - 1e-9
    except Exception:
        monotonic_ok = False  # inconclusive checks must not report success

    score = ModelScore(
        probability_of_default=prob_default,
        credit_score=_score_to_credit_score(prob_default),
        risk_tier=_risk_tier(prob_default),
        monotonic_violation_check=monotonic_ok,
    )

    # ── SHAP explanations (raw model log-odds) ─────────────────────────────
    shap_dict = _compute_shap_dict(lm, X)
    explanations = shap_dict_to_explainable(shap_dict, features)

    # ── Decision ───────────────────────────────────────────────────────────
    if prob_default < policy["approve_below"]:
        decision = "approved"
    elif prob_default < policy["deny_at_or_above"]:
        decision = "manual_review"
    else:
        decision = "denied"

    # Affordability gate: a payment the applicant cannot carry is denied
    # even with a clean model score, and a heavy payment demotes an
    # approval to manual review.
    affordability_applied = False
    if emi_ratio > EMI_RATIO_DENY:
        if decision != "denied":
            affordability_applied = True
        decision = "denied"
    elif emi_ratio > EMI_RATIO_MANUAL_REVIEW and decision == "approved":
        affordability_applied = True
        decision = "manual_review"

    # Thin-file guardrail overrides everything: too little data to decide.
    thin_reasons = _thin_file_reasons(policy, features, history_days, n_transactions_90d)
    if thin_reasons:
        decision = "insufficient_data"

    # ── Adverse action report (on denial) ──────────────────────────────────
    adverse_action = None
    if decision == "denied":
        adverse_action = build_adverse_action_report(
            borrower_id=borrower_id,
            account_id=account_id,
            application_date=application_date,
            score=score,
            features=features,
            shap_values=shap_dict,
            decision=decision,
        )

    metadata = {
        "model": lm.name,
        "model_version": MODEL_VERSION,
        "decision_thresholds": {
            "approved_below": policy["approve_below"],
            "denied_at_or_above": policy["deny_at_or_above"],
        },
        "probability_of_default_raw": round(prob_raw, 6),
        "calibrated": lm.calibrator is not None,
        "shap_base_value": _shap_base_value(lm),
        "shap_units": "log-odds of the uncalibrated model",
        "estimated_monthly_income": round(estimated_monthly_income, 2),
        "monthly_emi_estimated": round(emi, 2),
        "emi_to_income_ratio": round(min(emi_ratio, 9.99), 4),
        "affordability_rate_assumed_pa": ASSUMED_ANNUAL_RATE,
        "affordability_gate_applied": affordability_applied,
        "declared_income_variance": (
            round(declared_variance, 4) if declared_variance is not None else None
        ),
        "income_declaration_mismatch": (
            declared_variance > 0.5 if declared_variance is not None else None
        ),
        "history_days": history_days,
        "n_transactions_90d": n_transactions_90d,
        "insufficient_data_reasons": thin_reasons,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    return UnderwriteResponse(
        borrower_id=borrower_id,
        account_id=account_id,
        decision=decision,
        score=score,
        features=features,
        explanations=explanations,
        adverse_action=adverse_action,
        categorized_transactions=categorized or [],
        metadata=metadata,
    )


@app.post("/underwrite", response_model=UnderwriteResponse)
async def underwrite(req: UnderwriteRequest) -> UnderwriteResponse:
    """
    Full underwriting pipeline for a single borrower application.

    Steps:
      1. Normalize & categorize transactions.
      2. Compute 30/60/90-day cash-flow features.
      3. Score with XGBoost, then calibrate (isotonic).
      4. Compute SHAP explanations.
      5. Decide (approved / manual_review / denied / insufficient_data).
      6. On denial, generate Adverse Action Report.

    Decision thresholds come from the chosen model's policy (``model``
    field; default "synthetic": approve below 0.35, deny at 0.60).
    Too little history or too few transactions returns
    insufficient_data regardless of score.
    """
    lm = _get_model(req.model)
    if _categorizer is None:
        raise HTTPException(status_code=503, detail="Categorizer not initialized.")

    try:
        normalized = normalize_transactions(
            [t.model_dump() for t in req.transactions],
            _categorizer,
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Transaction normalization failed: {e}")

    # All supplied transactions must belong to the account being
    # underwritten; pooling foreign accounts would corrupt the features.
    if any(txn.account_id != req.account_id for txn in normalized):
        raise HTTPException(
            status_code=422,
            detail="transactions contain account_ids other than the requested account_id",
        )

    app_date = req.application_date
    latest_txn_date = max(txn.transaction_date for txn in normalized)
    earliest_txn_date = min(txn.transaction_date for txn in normalized)
    if (app_date - latest_txn_date).days > 30:
        raise HTTPException(
            status_code=422,
            detail="application_date is more than 30 days after the latest transaction",
        )
    features: FeatureSummary = compute_features(normalized, reference_date=app_date)

    cutoff_90d = app_date - timedelta(days=90)
    n_txns_90d = sum(1 for t in normalized if cutoff_90d < t.transaction_date <= app_date)

    categorized = [
        CategorizedTransaction(
            transaction_id=t.transaction_id,
            transaction_date=t.transaction_date,
            description=t.description,
            amount=t.amount,
            category=t.category,
            mcc=t.mcc,
            balance_after=t.balance_after,
            is_risk_mcc=t.is_risk_mcc,
        )
        for t in normalized
    ]

    return _score_and_decide(
        lm=lm,
        features=features,
        borrower_id=req.borrower_id,
        account_id=req.account_id,
        application_date=app_date,
        loan_amount_requested=req.loan_amount_requested,
        loan_term_months=req.loan_term_months,
        monthly_income_declared=req.monthly_income_declared,
        history_days=(latest_txn_date - earliest_txn_date).days,
        n_transactions_90d=n_txns_90d,
        categorized=categorized,
        extra_metadata={"n_transactions_processed": len(normalized)},
    )


@app.post("/score", response_model=UnderwriteResponse)
async def score_features(req: ScoreFeaturesRequest) -> UnderwriteResponse:
    """
    What-if scoring: run the decision logic on a supplied feature vector.

    Used by the UI sliders. Same model, calibration, affordability gate,
    thin-file guardrail and adverse-action mapping as /underwrite.
    """
    lm = _get_model(req.model)
    return _score_and_decide(
        lm=lm,
        features=req.features,
        borrower_id=req.borrower_id,
        account_id=req.account_id,
        application_date=req.application_date or date.today(),
        loan_amount_requested=req.loan_amount_requested,
        loan_term_months=req.loan_term_months,
        history_days=req.history_days,
        n_transactions_90d=req.n_transactions_90d,
    )
