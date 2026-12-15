"""
Train the XGBoost credit model with monotonic constraints,
run Fairlearn bias audit, and persist model + SHAP explainer.

    python -m src.train_model                    # synthetic personas → models/
    python -m src.train_model --dataset berka    # real Berka loans   → models/berka/

Evaluation uses 5-fold out-of-fold (OOF) predictions grouped by borrower:
every metric is computed on predictions for borrowers the fold's model
never saw. The calibrator is fitted on those OOF predictions, and the
final model is refit on all data.

Training data (synthetic)
-------------------------
Synthetic transactions in ``data/synthetic_transactions.json``
are featurized per borrower-account, then labelled by persona:
  - stable_salaried    → non-default (label 0)
  - irregular_freelancer → mixed (label 0 or 1, weighted 70/30)
  - over_indebted      → default (label 1)
  - gambling_risk      → default (label 1)

Sensitive attributes for the bias audit: an independent synthetic
audit group (balanced within each persona; see
_audit group assignment in _build_training_frame).
Persona cannot be the audit attribute because it determines the
label by construction. In production this would be a real protected
attribute like gender/age, collected separately, NEVER used as a
model feature, and used only for auditing.

Monotonic constraints
---------------------
Rationale: as a risk feature worsens (higher expense ratio, higher
gambling spend, lower balance), P(default) must not decrease.

  increasing (1):  expense_ratio, income_volatility, gambling_amount,
                   n_gambling, n_cash_advance, overdraft_count
  decreasing (-1): total_income, avg_daily_balance, min_balance,
                   net_cash_flow, n_income_days
  unconstrained (0): others
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from .calibration import ProbabilityCalibrator
from .categorizer import CategorizerConfig, TransactionCategorizer, normalize_transactions
from .feature_engineering import compute_features, features_to_dict

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_transactions.json"
MODELS_DIR = PROJECT_ROOT / "models"
CAT_PATH = MODELS_DIR / "categorizer.pkl"

# Each dataset trains into its own directory. The API loads every
# directory that contains a model.
MODEL_DIRS = {
    "synthetic": MODELS_DIR,
    "berka": MODELS_DIR / "berka",
}

# Decision policy, saved with the model and applied by the API. The
# fairness audit uses the same approve cutoff, so it measures the
# decision the API actually makes.
POLICIES = {
    "synthetic": {
        "approve_below": 0.35,
        "deny_at_or_above": 0.60,
        "min_history_days": 60,
        "min_transactions_90d": 20,
        "min_transactions_30d": 10,
    },
    # Berka's base default rate is 11%, so the cutoffs sit closer to it.
    # Its accounts average ~7 transactions a month (no card-level detail),
    # so the density rules are lower. Illustrative policy, not a
    # recommendation.
    "berka": {
        "approve_below": 0.15,
        "deny_at_or_above": 0.40,
        "min_history_days": 60,
        "min_transactions_90d": 10,
        "min_transactions_30d": 3,
    },
}

XGB_PARAMS = {
    "synthetic": dict(n_estimators=300, max_depth=5, learning_rate=0.08,
                      subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5, reg_alpha=0.1),
    # 682 rows: shallow trees and strong regularisation.
    "berka": dict(n_estimators=250, max_depth=2, learning_rate=0.04, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, reg_alpha=0.5),
}
CALIBRATION_METHOD = {"synthetic": "isotonic", "berka": "sigmoid"}

# ── Feature list (must match FeatureSummary fields) ─────────────────────────
FEATURE_NAMES = [
    "total_income_30d",
    "total_expense_30d",
    "total_income_60d",
    "total_expense_60d",
    "total_income_90d",
    "total_expense_90d",
    "avg_daily_balance_30d",
    "min_balance_30d",
    "n_transactions_30d",
    "n_income_days_30d",
    "income_volatility_30d",
    "expense_ratio_30d",
    "net_cash_flow_90d",
    "n_gambling_txns_90d",
    "gambling_amount_90d",
    "n_cash_advance_txns_90d",
    "overdraft_count_30d",
    "n_unique_merchants_90d",
]

# Monotonic constraints: +1 means P(default) increases with feature,
# -1 means P(default) decreases, 0 unconstrained.
MONOTONIC_CONSTRAINTS = {
    "total_income_30d": -1,
    "total_expense_30d": 0,       # ambiguous: high spend may be high income
    "total_income_60d": -1,
    "total_expense_60d": 0,
    "total_income_90d": -1,
    "total_expense_90d": 0,
    "avg_daily_balance_30d": -1,
    "min_balance_30d": -1,
    "n_transactions_30d": 0,     # volume alone is ambiguous
    "n_income_days_30d": -1,     # more income days → lower risk
    "income_volatility_30d": 1,
    "expense_ratio_30d": 1,
    "net_cash_flow_90d": -1,
    "n_gambling_txns_90d": 1,
    "gambling_amount_90d": 1,
    "n_cash_advance_txns_90d": 1,
    "overdraft_count_30d": 1,
    "n_unique_merchants_90d": 0,  # diversity is not monotonic
}

MONOTONIC_TUPLE = tuple(MONOTONIC_CONSTRAINTS[f] for f in FEATURE_NAMES)

# ── Persona → label mapping ──────────────────────────────────────────────────
PERSONA_LABELS: dict[str, float] = {
    "stable_salaried": 0.0,
    "irregular_freelancer": 0.3,   # handled specially below — weighted sampling
    "over_indebted": 1.0,
    "gambling_risk": 1.0,
}


def _build_training_frame(categorizer: TransactionCategorizer) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Load synthetic transactions, group by borrower-account, featurize,
    and assign default labels. Returns (X, y, audit_groups, account_ids).

    Labels are assigned **per borrower** (in particular, a freelancer's
    stochastic label is drawn once per account, not per window), and
    account_ids are returned so the train/test split can be grouped by
    borrower — overlapping windows of one borrower must never straddle
    the split.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Synthetic data not found at {DATA_PATH}. "
            "Run `python data/generate_synthetic_data.py` first."
        )

    with open(DATA_PATH) as f:
        raw = json.load(f)

    raw_txns = raw["transactions"]
    # Convert synthetic format → TransactionNormalized-friendly dicts
    converted = []
    for t in raw_txns:
        converted.append(
            {
                "transaction_id": t["id"],
                "account_id": t.get("account_id") or f"acc_{t['persona']}",
                "raw_date": t["date_raw"],
                "description": t["description"],
                "amount": t["amount"],
                "direction": "credit" if t["amount"] >= 0 else "debit",
                "mcc": t["mcc"],
                "balance_after": t["balance_after"],
                "currency": "INR",
            }
        )

    normalized = normalize_transactions(converted, categorizer)

    # Group by account_id: the generator emits one account per borrower.
    # Each sample is a 90-day window slid over that borrower's history.
    rng = np.random.default_rng(seed=42)

    rows: list[dict] = []
    labels: list[float] = []
    sensitive: list[str] = []
    groups: list[str] = []

    # Group normalized txns by account_id (persona)
    by_account: dict[str, list] = {}
    for txn in normalized:
        by_account.setdefault(txn.account_id, []).append(txn)

    # Sliding 90-day windows per borrower account.
    # account_id format: acc_<persona>_<idx> -> persona is the middle part.
    def _persona_of(account_id: str) -> str:
        parts = account_id.split("_")
        return "_".join(parts[1:-1]) if len(parts) >= 3 else account_id.replace("acc_", "")

    # Independent audit attribute (synthetic stand-in for a protected
    # attribute such as gender/age band). It must be independent of
    # persona/label by construction -- persona determines the label, so
    # using it as the sensitive attribute would make demographic parity
    # meaningless (always maximally violated). Accounts are assigned
    # alternately within each persona, so both audit groups contain the
    # same persona mix and the audit measures the model, not sampling
    # noise in group composition. In production, replace with the real
    # protected attribute, collected separately and NEVER used as a
    # model feature.
    _audit_assignments: dict[str, str] = {}
    _persona_counter: dict[str, int] = {}
    for _acct in by_account:
        _p = _persona_of(_acct)
        _n = _persona_counter.get(_p, 0)
        _audit_assignments[_acct] = "group_a" if _n % 2 == 0 else "group_b"
        _persona_counter[_p] = _n + 1

    def _audit_group(account_id: str) -> str:
        return _audit_assignments[account_id]

    for account_id, txns in by_account.items():
        persona = _persona_of(account_id)
        if persona not in PERSONA_LABELS:
            raise ValueError(f"Unknown persona {persona!r} for account {account_id!r}")
        # One label per borrower. Freelancers are stochastic at the
        # borrower level (30% positive), never re-rolled per window.
        if persona == "irregular_freelancer":
            borrower_label = 1.0 if rng.random() < 0.3 else 0.0
        else:
            borrower_label = PERSONA_LABELS[persona]

        txns_sorted = sorted(txns, key=lambda t: t.transaction_date)
        # Sliding windows: start dates offset by 15 days
        start = txns_sorted[0].transaction_date
        end = txns_sorted[-1].transaction_date
        cursor = start
        while cursor + timedelta(days=90) <= end:
            window_end = cursor + timedelta(days=90)
            window_txns = [t for t in txns_sorted if cursor < t.transaction_date <= window_end]
            if len(window_txns) >= 20:  # minimum density
                feats = compute_features(window_txns, reference_date=window_end)
                fd = features_to_dict(feats)
                rows.append(fd)
                labels.append(borrower_label)
                # Sensitive attribute for audit only (never a feature)
                sensitive.append(_audit_group(account_id))
                groups.append(account_id)
            cursor += timedelta(days=15)

    X_df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(labels, name="default")
    sens = pd.DataFrame({"audit_group": sensitive})
    grp = pd.Series(groups, name="account_id")

    return X_df, y, sens, grp


def _build_berka_frame(categorizer: TransactionCategorizer):
    """
    One row per real Berka loan: features from transactions before the
    loan date, label 1 for status B/D. Sensitive attributes are the
    owner's gender and age band (audit only, never features).
    """
    from . import berka

    if not berka.available():
        raise FileNotFoundError(
            "Berka data not found. Run `python -m src.berka download` first."
        )
    loans = berka.load_loans()
    rows, ids = [], []
    for loan in loans.itertuples():
        app = berka.application(loan.account_id)
        normalized = normalize_transactions(app["transactions"], categorizer)
        ref = datetime.fromisoformat(app["application_date"]).date()
        rows.append(features_to_dict(compute_features(normalized, reference_date=ref)))
        ids.append(app["account_id"])

    X_df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(loans["label"].astype(float).to_numpy(), name="default")
    sens = loans[["gender", "age_band"]].reset_index(drop=True)
    grp = pd.Series(ids, name="account_id")
    extra = loans[["loan_id", "date", "status"]].reset_index(drop=True)
    return X_df, y, sens, grp, extra


def _ks_statistic(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Kolmogorov-Smirnov: max gap between the two classes' score CDFs."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


def _bootstrap_auc_ci(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0
) -> list[float]:
    """95% CI for AUC, resampling whole borrowers (windows of one borrower
    are correlated, so resampling rows would understate the uncertainty)."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]
    aucs = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))]


def _new_xgb(dataset: str) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        **XGB_PARAMS[dataset],
        monotone_constraints=MONOTONIC_TUPLE,
        eval_metric="logloss",
        random_state=42,
    )


def _new_baseline():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def _fairness(y_true, y_pred, sensitive: pd.DataFrame, cutoff: float, caveat: str) -> dict:
    try:
        from fairlearn.metrics import (
            MetricFrame,
            demographic_parity_difference,
            equalized_odds_difference,
        )
    except ImportError:
        return {"note": "fairlearn not available"}

    report = {"decision_cutoff": cutoff, "caveat": caveat, "attributes": {}}
    for attr in sensitive.columns:
        groups = sensitive[attr].to_numpy()
        dp = demographic_parity_difference(y_true, y_pred, sensitive_features=groups)
        eo = equalized_odds_difference(y_true, y_pred, sensitive_features=groups)
        mf = MetricFrame(
            metrics={
                "approval_rate": lambda yt, yp: 1.0 - np.mean(yp),
                "default_rate": lambda yt, yp: float(np.mean(yt)),
                "n": lambda yt, yp: float(len(yt)),
            },
            y_true=y_true, y_pred=y_pred, sensitive_features=groups,
        )
        print(f"  {attr}: DP diff {dp:.3f}, EO diff {eo:.3f}")
        print(mf.by_group.round(3).to_string())
        report["attributes"][attr] = {
            "demographic_parity_difference": float(dp),
            "equalized_odds_difference": float(eo),
            "by_group": mf.by_group.to_dict(orient="index"),
            "passed_dp_threshold": bool(dp < 0.20),
            "passed_eo_threshold": bool(eo < 0.20),
        }
    return report


def train_and_evaluate(dataset: str = "synthetic") -> dict:
    """
    Full training pipeline for ``dataset`` ("synthetic" or "berka"):
      1. Build the feature frame.
      2. 5-fold grouped OOF predictions for XGBoost and a logistic-
         regression baseline.
      3. Fit the calibrator on the OOF predictions.
      4. Metrics on OOF predictions: AUC (+ bootstrap 95% CI), Gini, KS,
         Brier raw/calibrated, calibration curve, ROC.
      5. Fairlearn audit at the policy's approve cutoff.
      6. Out-of-time check (Berka): train on loans before 1997, test after.
      7. Refit on all data; persist model, calibrator, explainer, metadata.
    """
    if dataset not in MODEL_DIRS:
        raise ValueError(f"unknown dataset {dataset!r}")
    out_dir = MODEL_DIRS[dataset]
    out_dir.mkdir(parents=True, exist_ok=True)
    policy = POLICIES[dataset]

    categorizer = TransactionCategorizer(
        CategorizerConfig(vocabulary={}, model_path=CAT_PATH)
    )
    categorizer.load_or_train()

    extra = None
    if dataset == "berka":
        X, y, sensitive, groups, extra = _build_berka_frame(categorizer)
    else:
        X, y, sensitive, groups = _build_training_frame(categorizer)

    y_np = y.to_numpy().astype(int)
    print(f"[{dataset}] samples: {len(X)}  borrowers: {groups.nunique()}  "
          f"defaults: {int(y_np.sum())} ({y_np.mean():.1%})")

    # ── Out-of-fold predictions ────────────────────────────────────────────
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros(len(X))
    oof_base = np.zeros(len(X))
    for tr, te in sgkf.split(X, y_np, groups):
        m = _new_xgb(dataset).fit(X.iloc[tr], y_np[tr])
        oof_raw[te] = m.predict_proba(X.iloc[te])[:, 1]
        b = _new_baseline().fit(X.iloc[tr], y_np[tr])
        oof_base[te] = b.predict_proba(X.iloc[te])[:, 1]

    calibrator = ProbabilityCalibrator(CALIBRATION_METHOD[dataset]).fit(oof_raw, y_np)
    oof_cal = calibrator.predict(oof_raw)

    auc = roc_auc_score(y_np, oof_raw)
    g_np = groups.to_numpy()
    auc_ci = _bootstrap_auc_ci(y_np, oof_raw, g_np)
    base_auc = roc_auc_score(y_np, oof_base)
    base_ci = _bootstrap_auc_ci(y_np, oof_base, g_np)
    ks = _ks_statistic(y_np, oof_raw)
    brier_raw = brier_score_loss(y_np, oof_raw)
    brier_cal = brier_score_loss(y_np, oof_cal)
    brier_base_rate = brier_score_loss(y_np, np.full(len(y_np), y_np.mean()))
    n_bins = 10 if len(X) > 1000 else 5
    frac_pos, mean_pred = calibration_curve(y_np, oof_cal, n_bins=n_bins, strategy="quantile")
    frac_pos_raw, mean_pred_raw = calibration_curve(y_np, oof_raw, n_bins=n_bins, strategy="quantile")
    fpr, tpr, _ = roc_curve(y_np, oof_cal)

    y_pred = (oof_cal >= policy["approve_below"]).astype(int)  # 1 = not approved
    print("── Out-of-fold evaluation ──")
    print(f"AUC {auc:.3f} (95% CI {auc_ci[0]:.3f}–{auc_ci[1]:.3f})  Gini {2 * auc - 1:.3f}  KS {ks:.3f}")
    print(f"Logistic-regression baseline AUC {base_auc:.3f} (95% CI {base_ci[0]:.3f}–{base_ci[1]:.3f})")
    print(f"Brier raw {brier_raw:.4f}  calibrated {brier_cal:.4f}  base-rate-only {brier_base_rate:.4f}")
    print(f"Approval rate at cutoff {policy['approve_below']}: {1 - y_pred.mean():.1%}  "
          f"default rate among approved: {y_np[y_pred == 0].mean() if (y_pred == 0).any() else float('nan'):.1%}")
    print(classification_report(y_np, y_pred, target_names=["approved", "not approved"], zero_division=0))

    # ── Fairness audit ─────────────────────────────────────────────────────
    print(f"── Fairness audit at approve cutoff {policy['approve_below']} ──")
    caveat = (
        "Audit groups are synthetic and assigned independently of the label, "
        "so this run can only show the pipeline works. It is not evidence "
        "that the model is fair to real groups."
        if dataset == "synthetic" else
        "Real owner gender and age band from the Berka client table. Group "
        "sizes are small (see n), so differences carry wide uncertainty. "
        "Age-band gaps may partly reflect real differences in default rate."
    )
    bias_report = _fairness(y_np, y_pred, sensitive, policy["approve_below"], caveat)

    # ── Out-of-time check (Berka) ──────────────────────────────────────────
    oot = None
    if extra is not None:
        cut = datetime(1997, 1, 1).date()
        early = (extra["date"] < cut).to_numpy()
        if early.sum() and (~early).sum() and y_np[~early].min() != y_np[~early].max():
            m = _new_xgb(dataset).fit(X[early], y_np[early])
            p = m.predict_proba(X[~early])[:, 1]
            oot = {
                "train_before": cut.isoformat(),
                "n_train": int(early.sum()), "n_test": int((~early).sum()),
                "defaults_test": int(y_np[~early].sum()),
                "auc": float(roc_auc_score(y_np[~early], p)),
                "caveat": "Later loans are mostly still running (status C/D), so "
                          "the label means 'in debt so far' rather than 'never repaid'.",
            }
            print(f"Out-of-time AUC (train < {cut}, test ≥): {oot['auc']:.3f} "
                  f"on {oot['n_test']} loans / {oot['defaults_test']} defaults")

    # ── Final model on all data ────────────────────────────────────────────
    model = _new_xgb(dataset).fit(X, y_np)
    explainer = shap.TreeExplainer(model)
    shap_base_value = float(np.ravel(explainer.expected_value)[-1])

    feature_stats = {
        name: {
            "p01": float(X[name].quantile(0.01)),
            "p50": float(X[name].quantile(0.50)),
            "p99": float(X[name].quantile(0.99)),
            "min": float(X[name].min()),
            "max": float(X[name].max()),
        }
        for name in FEATURE_NAMES
    }

    joblib.dump(model, out_dir / "xgboost_model.joblib")
    joblib.dump(calibrator, out_dir / "calibrator.joblib")
    with open(out_dir / "shap_explainer.pkl", "wb") as f:
        pickle.dump(explainer, f)
    with open(out_dir / "feature_names.json", "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)
    if extra is not None:
        # Out-of-fold PD per loan, so the UI can show an honest score for
        # loans the final model was trained on.
        pd.DataFrame({
            "account_id": groups, "loan_id": extra["loan_id"], "status": extra["status"],
            "label": y_np, "oof_pd": oof_cal,
        }).to_csv(out_dir / "oof_predictions.csv", index=False)
    print(f"\n[OK] Saved model, calibrator, explainer to {out_dir}")

    limitations = {
        "synthetic": [
            "Trained on synthetic personas: metrics measure how well the model "
            "separates the generator's personas, not real repayment risk.",
            "No reject inference: real lenders only observe outcomes for approved loans.",
            "Fairness audit groups are synthetic.",
        ],
        "berka": [
            "Small sample: 682 loans and 76 defaults, so every metric has a wide "
            "confidence interval (shown).",
            "1990s Czech bank data in CZK. No merchant detail, so gambling and "
            "most spending categories are absent; the model relies on income, "
            "balances and overdrafts.",
            "Reject inference is impossible: only granted loans are in the data.",
            "Running loans (status C/D) have not finished, so some 'good' loans "
            "may still default.",
        ],
    }[dataset]

    meta = {
        "model_name": dataset,
        "model_version": "1.2.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data": {
            "synthetic": "synthetic (data/generate_synthetic_data.py, 4 personas)",
            "berka": "Berka PKDD'99 Czech bank: real loans 1993–1998 (data/berka/)",
        }[dataset],
        "evaluation": "5-fold out-of-fold, grouped by borrower",
        "n_samples": int(len(X)),
        "n_borrowers": int(groups.nunique()),
        "n_defaults": int(y_np.sum()),
        "default_rate": float(y_np.mean()),
        "calibration_method": calibrator.method,
        "policy": policy,
        "metrics": {
            "auc": float(auc),
            "auc_ci95": auc_ci,
            "gini": float(2 * auc - 1),
            "ks": ks,
            "brier_raw": float(brier_raw),
            "brier_calibrated": float(brier_cal),
            "brier_base_rate": float(brier_base_rate),
            "baseline_logreg_auc": float(base_auc),
            "baseline_logreg_auc_ci95": base_ci,
            "approval_rate_at_cutoff": float(1 - y_pred.mean()),
        },
        "out_of_time": oot,
        "calibration_curve": {
            "calibrated": {"mean_predicted": mean_pred.tolist(), "fraction_positive": frac_pos.tolist()},
            "raw": {"mean_predicted": mean_pred_raw.tolist(), "fraction_positive": frac_pos_raw.tolist()},
        },
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "shap_base_value": shap_base_value,
        "feature_names": FEATURE_NAMES,
        "monotonic_constraints": dict(MONOTONIC_CONSTRAINTS),
        "feature_stats": feature_stats,
        "class_distribution": {str(k): int(v) for k, v in Counter(y_np.tolist()).items()},
        "bias_audit": bias_report,
        "limitations": limitations,
    }
    with open(out_dir / "training_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=sorted(MODEL_DIRS), default="synthetic")
    train_and_evaluate(parser.parse_args().dataset)
