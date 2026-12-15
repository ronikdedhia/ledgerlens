"""
Streamlit UI for LedgerLens, the explainable cash-flow underwriting engine.

Run:
    streamlit run ui/app.py

Backend
-------
By default the UI runs the FastAPI app in-process through
``fastapi.testclient.TestClient``: same endpoints and code path as the
real service, without starting a server. Set ``LEDGERLENS_API_URL``
(e.g. http://localhost:8000) to call a running API instead.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ui.statement import parse_upload  # noqa: E402

DATA_PATH = ROOT / "data" / "synthetic_transactions.json"
API_URL = os.environ.get("LEDGERLENS_API_URL", "").rstrip("/")

PERSONA_LABELS = {
    "stable_salaried": "Stable salaried",
    "irregular_freelancer": "Irregular freelancer",
    "over_indebted": "Over-indebted",
    "gambling_risk": "Gambling risk",
}
DECISION_STYLE = {
    "approved": ("Approved", "#1a7f37"),
    "manual_review": ("Manual review", "#b08800"),
    "denied": ("Denied", "#cf222e"),
    "insufficient_data": ("Insufficient data", "#57606a"),
}
FEATURE_LABELS = {
    "total_income_30d": "Income, 30d",
    "total_expense_30d": "Expenses, 30d",
    "total_income_60d": "Income, 60d",
    "total_expense_60d": "Expenses, 60d",
    "total_income_90d": "Income, 90d",
    "total_expense_90d": "Expenses, 90d",
    "avg_daily_balance_30d": "Avg daily balance, 30d",
    "min_balance_30d": "Min balance, 30d",
    "n_transactions_30d": "Transactions, 30d",
    "n_income_days_30d": "Income days, 30d",
    "income_volatility_30d": "Income volatility, 30d",
    "expense_ratio_30d": "Expense / income, 30d",
    "net_cash_flow_90d": "Net cash flow, 90d",
    "n_gambling_txns_90d": "Gambling txns, 90d",
    "gambling_amount_90d": "Gambling spend, 90d",
    "n_cash_advance_txns_90d": "Cash-advance txns, 90d",
    "overdraft_count_30d": "Overdrafts, 30d",
    "n_unique_merchants_90d": "Unique merchants, 90d",
}
# Features exposed as what-if sliders: (name, is_integer)
WHAT_IF_FEATURES = [
    ("total_income_30d", False),
    ("expense_ratio_30d", False),
    ("income_volatility_30d", False),
    ("avg_daily_balance_30d", False),
    ("min_balance_30d", False),
    ("net_cash_flow_90d", False),
    ("n_gambling_txns_90d", True),
    ("gambling_amount_90d", False),
    ("n_cash_advance_txns_90d", True),
    ("overdraft_count_30d", True),
]
RISK_CATEGORIES = {"gambling", "cash_advance"}

st.set_page_config(page_title="LedgerLens", page_icon="🔍", layout="wide")


# ── Backend client ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model…")
def _in_process_client():
    from fastapi.testclient import TestClient

    from src.api import app

    client = TestClient(app)
    client.__enter__()  # runs the FastAPI lifespan (loads model, explainer)
    return client


def api(method: str, path: str, payload: dict | None = None, params: dict | None = None) -> dict:
    if API_URL:
        resp = httpx.request(method, API_URL + path, json=payload, params=params, timeout=60)
    else:
        resp = _in_process_client().request(method, path, json=payload, params=params)
    if resp.status_code >= 400:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"{path} returned {resp.status_code}: {detail}")
    return resp.json()


# ── Data sources ────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading sample borrowers…")
def load_samples() -> dict[str, list[dict]]:
    if not DATA_PATH.exists():
        return {}
    raw = json.loads(DATA_PATH.read_text())["transactions"]
    by_account: dict[str, list[dict]] = {}
    for t in raw:
        by_account.setdefault(t["account_id"], []).append(t)
    return by_account


BERKA_STATUS = {
    "A": "finished, repaid",
    "B": "finished, NOT repaid",
    "C": "running, on schedule",
    "D": "running, in debt",
}
BERKA_OOF_PATH = ROOT / "models" / "berka" / "oof_predictions.csv"


@st.cache_data(show_spinner="Loading Berka loans…")
def load_berka_loans() -> pd.DataFrame | None:
    from src import berka

    if not berka.available():
        return None
    loans = berka.load_loans()[["loan_id", "account_id", "date", "amount", "duration", "status", "label"]]
    if BERKA_OOF_PATH.exists():
        oof = pd.read_csv(BERKA_OOF_PATH)[["loan_id", "oof_pd"]]
        loans = loans.merge(oof, on="loan_id", how="left")
    return loans


@st.cache_data(show_spinner="Building application from pre-loan transactions…")
def berka_application(account_id: int) -> dict:
    from src import berka

    return berka.application(account_id)


def persona_of(account_id: str) -> str:
    return "_".join(account_id.split("_")[1:-1])


def sample_to_transactions(account_id: str, rows: list[dict]) -> list[dict]:
    return [
        {
            "transaction_id": f"{t['id']}_{i}",
            "account_id": account_id,
            "raw_date": t["date_raw"],
            "description": t["description"],
            "amount": t["amount"],
            "direction": "credit" if t["amount"] >= 0 else "debit",
            "mcc": t["mcc"],
            "balance_after": t["balance_after"],
        }
        for i, t in enumerate(rows)
    ]


# ── Sidebar: applicant input ────────────────────────────────────────────────
st.sidebar.title("🔍 LedgerLens")
st.sidebar.caption(
    "Cash-flow credit underwriting with SHAP explanations. "
    f"Backend: {'API at ' + API_URL if API_URL else 'in-process'}."
)

samples = load_samples()
berka_loans = load_berka_loans()
try:
    loaded_models = api("GET", "/models")["models"]
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

sources = ["Sample borrower"]
if berka_loans is not None and "berka" in loaded_models:
    sources.append("Berka loan (real)")
sources.append("Upload statement")
source = st.sidebar.radio("Applicant data", sources)

account_id, transactions = None, []
model_name = "synthetic"
berka_loan = None
default_amount, default_term, application_date = 12000, 12, None
if source == "Sample borrower":
    if not samples:
        st.sidebar.error("No sample data. Run `python data/generate_synthetic_data.py`.")
    else:
        persona = st.sidebar.selectbox(
            "Persona", list(PERSONA_LABELS), format_func=PERSONA_LABELS.get
        )
        accounts = sorted(a for a in samples if persona_of(a) == persona)
        account_id = st.sidebar.selectbox(
            "Borrower", accounts, format_func=lambda a: f"#{int(a.rsplit('_', 1)[1])}",
            # Keyed per persona so switching persona resets the borrower
            # instead of keeping an account from the previous persona.
            key=f"borrower_{persona}",
        )
        transactions = sample_to_transactions(account_id, samples[account_id])
        st.sidebar.caption(
            "Synthetic data, scored by the synthetic model. It was trained on "
            "these personas, so decisions on them look cleaner than they would "
            "on real statements."
        )
elif source == "Berka loan (real)":
    model_name = "berka"
    outcome = st.sidebar.selectbox("Actual outcome", ["All", "Defaulted (B/D)", "Repaid / on schedule (A/C)"])
    pool = berka_loans
    if outcome.startswith("Defaulted"):
        pool = pool[pool["label"] == 1]
    elif outcome.startswith("Repaid"):
        pool = pool[pool["label"] == 0]
    loan_id = st.sidebar.selectbox(
        "Loan", pool["loan_id"].tolist(), key=f"berka_loan_{outcome}",
        format_func=lambda i: f"Loan {i} ({berka_loans.set_index('loan_id').at[i, 'date']})",
    )
    berka_loan = berka_loans.set_index("loan_id").loc[loan_id]
    app_req = berka_application(int(berka_loan["account_id"]))
    account_id, transactions = app_req["account_id"], app_req["transactions"]
    default_amount, default_term = int(app_req["loan_amount_requested"]), app_req["loan_term_months"]
    application_date = app_req["application_date"]
    st.sidebar.caption(
        "Real 1990s Czech bank data (CZK). The application uses only "
        "transactions before the loan date, and the requested amount and "
        "term of the real loan."
    )
else:
    upload = st.sidebar.file_uploader("Bank statement (CSV or JSON)", type=["csv", "json"])
    st.sidebar.caption("CSV columns: `date, description, amount`, optional `mcc, balance_after`. "
                       "Debits negative, credits positive.")
    if upload is not None:
        try:
            account_id, transactions = parse_upload(upload)
        except Exception as e:  # noqa: BLE001 — show any parse problem to the user
            st.sidebar.error(f"Could not read file: {e}")
    model_name = st.sidebar.radio(
        "Score with model", sorted(loaded_models), horizontal=True,
        help="synthetic: trained on generated personas. berka: trained on real Czech loans (CZK).",
    )

st.sidebar.divider()
loan_amount = st.sidebar.number_input("Loan amount", min_value=1000, value=default_amount, step=1000,
                                      key=f"amount_{account_id}")
loan_term = st.sidebar.slider("Term (months)", 1, 60, default_term, key=f"term_{account_id}")
declared = st.sidebar.number_input("Declared monthly income (optional)", min_value=0, value=0, step=500)

if not transactions:
    st.title("LedgerLens")
    st.info("Choose a sample borrower or upload a statement in the sidebar.")
    st.stop()

request = {
    "borrower_id": account_id,
    "account_id": account_id,
    "loan_amount_requested": float(loan_amount),
    "loan_term_months": int(loan_term),
    "transactions": transactions,
    "model": model_name,
}
if application_date:
    request["application_date"] = application_date
if declared > 0:
    request["monthly_income_declared"] = float(declared)

try:
    result = api("POST", "/underwrite", request)
    card = api("GET", "/model-card", params={"model": model_name})
except Exception as e:  # noqa: BLE001
    st.error(str(e))
    st.stop()

meta = result["metadata"]
score = result["score"]
features = result["features"]


def decision_badge(decision: str, size: str = "1.6rem") -> str:
    label, colour = DECISION_STYLE.get(decision, (decision, "#57606a"))
    return (f"<span style='background:{colour};color:white;padding:0.25em 0.7em;"
            f"border-radius:0.4em;font-size:{size};font-weight:600'>{label}</span>")


# ── Header ──────────────────────────────────────────────────────────────────
st.title(f"Applicant {account_id}")
st.markdown(decision_badge(result["decision"]), unsafe_allow_html=True)
st.caption(f"Scored by the **{model_name}** model: {card.get('data', '')}")
if berka_loan is not None:
    actual = BERKA_STATUS[berka_loan["status"]]
    colour = "#cf222e" if berka_loan["label"] == 1 else "#1a7f37"
    oof = berka_loan.get("oof_pd")
    oof_txt = (f" Out-of-fold P(default), from a model that never saw this loan: **{oof:.1%}**."
               if pd.notna(oof) else "")
    st.markdown(
        f"Actual outcome: <span style='color:{colour};font-weight:600'>status "
        f"{berka_loan['status']}, {actual}</span>.{oof_txt}",
        unsafe_allow_html=True,
    )
    st.caption("The live score comes from the final model, which was trained on all 682 loans "
               "including this one. The out-of-fold number is the honest one.")
st.write("")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Credit score", score["credit_score"])
c2.metric("P(default)", f"{score['probability_of_default']:.1%}",
          help=f"Calibrated. Uncalibrated model output: {meta['probability_of_default_raw']:.1%}")
c3.metric("Risk tier", score["risk_tier"].title())
c4.metric("EMI / income", f"{meta['emi_to_income_ratio']:.0%}",
          help=f"Estimated EMI {meta['monthly_emi_estimated']:,.0f} at an assumed "
               f"{meta['affordability_rate_assumed_pa']:.0%} p.a. vs estimated monthly "
               f"income {meta['estimated_monthly_income']:,.0f}")
c5.metric("History", f"{meta['history_days']} days", f"{meta['n_transactions_processed']} txns",
          delta_color="off")

tabs = st.tabs(["Decision", "Transactions", "Cash flow", "Explanation", "What-if", "Model card"])

# ── Decision tab ────────────────────────────────────────────────────────────
with tabs[0]:
    if result["decision"] == "insufficient_data":
        st.warning("The engine will not score this applicant: there is too little data.")
        for r in meta["insufficient_data_reasons"]:
            st.write(f"- {r}")
        st.caption("Under Reg B this would be a notice of incompleteness, not an adverse-action denial.")
    if meta["affordability_gate_applied"]:
        st.info("The affordability check changed the model's decision: the proposed EMI is "
                f"{meta['emi_to_income_ratio']:.0%} of estimated monthly income.")
    if meta.get("income_declaration_mismatch"):
        st.warning(f"Declared income differs from income seen in the statement by "
                   f"{meta['declared_income_variance']:.0%}.")

    aa = result["adverse_action"]
    if aa:
        st.subheader("Adverse-action notice")
        reasons = [aa["primary_reason"], *aa["secondary_reasons"]]
        letter = "\n".join([
            f"Applicant: {aa['borrower_id']}",
            f"Date of application: {aa['application_date']}",
            "",
            "We are unable to approve your application at this time.",
            "",
            "Principal reasons for our decision:",
            *[f"  {i}. {r}" for i, r in enumerate(reasons, 1)],
            "",
            f"Credit score used: {aa['credit_score']} (scale 300–850).",
            f"Estimated probability of default: {aa['probability_of_default']:.0%}.",
            "",
            f"Internal reason codes: {', '.join(aa['ecoa_reason_codes'])} "
            f"/ {', '.join(aa['rbi_reason_codes'])}",
        ])
        st.code(letter, language=None)
        st.download_button("Download notice (.txt)", letter, file_name=f"adverse_action_{account_id}.txt")
        st.caption("Reason codes are this engine's internal identifiers. Reg B requires the "
                   "plain-language reasons; RBI does not publish reason codes.")
    elif result["decision"] in ("approved", "manual_review"):
        st.success("No adverse-action notice: the application was not denied.")

    st.subheader("Key features")
    key = ["total_income_30d", "expense_ratio_30d", "income_volatility_30d", "net_cash_flow_90d",
           "min_balance_30d", "n_gambling_txns_90d", "n_cash_advance_txns_90d", "overdraft_count_30d"]
    st.dataframe(
        pd.DataFrame({"Feature": [FEATURE_LABELS[k] for k in key],
                      "Value": [round(features[k], 3) for k in key]}),
        hide_index=True, width="stretch",
    )

# ── Transactions tab ────────────────────────────────────────────────────────
txn_df = pd.DataFrame(result["categorized_transactions"])
txn_df["transaction_date"] = pd.to_datetime(txn_df["transaction_date"])
with tabs[1]:
    cats = sorted(txn_df["category"].unique())
    chosen = st.multiselect("Categories", cats, default=cats)
    view = txn_df[txn_df["category"].isin(chosen)].sort_values("transaction_date", ascending=False)
    st.dataframe(
        view[["transaction_date", "description", "amount", "category", "mcc", "balance_after"]],
        hide_index=True, width="stretch",
        column_config={"transaction_date": st.column_config.DateColumn("Date"),
                       "amount": st.column_config.NumberColumn("Amount", format="%.2f")},
    )
    spend = (txn_df[txn_df["amount"] < 0].groupby("category")["amount"].sum().abs()
             .sort_values(ascending=True))
    fig = go.Figure(go.Bar(x=spend.values, y=spend.index, orientation="h",
                           marker_color=["#cf222e" if c in RISK_CATEGORIES else "#0969da"
                                         for c in spend.index]))
    fig.update_layout(title="Spend by category", height=380, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

# ── Cash-flow tab ───────────────────────────────────────────────────────────
with tabs[2]:
    bal = txn_df.dropna(subset=["balance_after"]).sort_values("transaction_date")
    if bal.empty:
        st.info("The statement has no running balances, so the balance chart is unavailable.")
    else:
        daily = bal.groupby("transaction_date")["balance_after"].last()
        fig = go.Figure(go.Scatter(x=daily.index, y=daily.values, mode="lines", name="Balance",
                                   line=dict(color="#0969da")))
        risky = bal[bal["category"].isin(RISK_CATEGORIES)]
        if not risky.empty:
            fig.add_trace(go.Scatter(
                x=risky["transaction_date"], y=risky["balance_after"], mode="markers",
                name="Gambling / cash advance", marker=dict(color="#cf222e", size=7),
                text=risky["description"], hovertemplate="%{text}<br>%{x|%d %b}<extra></extra>"))
        fig.add_hline(y=0, line_dash="dot", line_color="#57606a")
        fig.update_layout(title="Daily closing balance", height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    monthly = txn_df.assign(month=txn_df["transaction_date"].dt.to_period("M").astype(str))
    inc = monthly[monthly["amount"] > 0].groupby("month")["amount"].sum()
    exp = monthly[monthly["amount"] < 0].groupby("month")["amount"].sum().abs()
    fig = go.Figure([go.Bar(x=inc.index, y=inc.values, name="Income", marker_color="#1a7f37"),
                     go.Bar(x=exp.index, y=exp.values, name="Expenses", marker_color="#cf222e")])
    fig.update_layout(title="Monthly income vs expenses", barmode="group", height=360,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")


# ── Explanation tab ─────────────────────────────────────────────────────────
def waterfall(explanations: list[dict], base: float, feats: dict, top_n: int = 10) -> go.Figure:
    ranked = sorted(explanations, key=lambda e: -abs(e["shap_value"]))
    top, rest = ranked[:top_n], ranked[top_n:]
    labels = [f"{FEATURE_LABELS.get(e['feature'], e['feature'])} = {feats[e['feature']]:,.2f}"
              for e in top]
    values = [e["shap_value"] for e in top]
    if rest:
        labels.append(f"{len(rest)} other features")
        values.append(sum(e["shap_value"] for e in rest))
    # y-axis is reversed below, so the list reads top to bottom: base,
    # largest contribution first, then the final score.
    fig = go.Figure(go.Waterfall(
        orientation="h",
        measure=["absolute", *["relative"] * len(values), "total"],
        y=["Average applicant", *labels, "This applicant"],
        x=[base, *values, base + sum(values)],
        increasing=dict(marker=dict(color="#cf222e")),
        decreasing=dict(marker=dict(color="#1a7f37")),
        totals=dict(marker=dict(color="#0969da")),
        text=[f"{base:+.2f}", *[f"{v:+.2f}" for v in values], f"{base + sum(values):+.2f}"],
    ))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10),
                      xaxis_title="Log-odds of default (higher = riskier)",
                      yaxis=dict(autorange="reversed"))
    return fig


with tabs[3]:
    base = meta.get("shap_base_value")
    if base is None:
        st.info("SHAP explainer not loaded.")
    else:
        st.caption("Each bar shows how much one feature pushed this applicant's risk above (red) "
                   "or below (green) the average applicant. Units are the model's log-odds, "
                   "before calibration.")
        st.plotly_chart(waterfall(result["explanations"], base, features), width="stretch")
        mapped = [e for e in result["explanations"] if e["ecoa_reason_code"]]
        if mapped:
            st.subheader("Features in the adverse region")
            st.dataframe(pd.DataFrame([{
                "Feature": FEATURE_LABELS.get(e["feature"], e["feature"]),
                "SHAP": round(e["shap_value"], 3),
                "Reason code": e["ecoa_reason_code"],
                "Reason": e["description"],
            } for e in mapped]), hide_index=True, width="stretch")

# ── What-if tab ─────────────────────────────────────────────────────────────
with tabs[4]:
    st.caption("Move the sliders to see how the decision responds. Each slider changes one "
               "feature on its own; in real data, income and the expense ratio move together. "
               "Uses the same model, calibration and rules as the main decision.")
    stats = card.get("feature_stats", {})
    edited = {k: v for k, v in features.items() if k != "emi_to_income_ratio"}
    cols = st.columns(2)
    for i, (name, is_int) in enumerate(WHAT_IF_FEATURES):
        s = stats.get(name, {})
        cur = float(features[name])
        lo = min(float(s.get("min", 0.0)), cur)
        hi = max(float(s.get("max", cur * 2 or 1.0)), cur)
        if lo == hi:
            hi = lo + 1
        with cols[i % 2]:
            if is_int:
                edited[name] = st.slider(FEATURE_LABELS[name], int(lo), int(hi) + 1, int(cur),
                                         key=f"wi_{account_id}_{name}")
            else:
                edited[name] = st.slider(FEATURE_LABELS[name], lo, hi, cur,
                                         key=f"wi_{account_id}_{name}")
    wi_loan = st.slider("Loan amount", 1000, max(200_000, 2 * int(loan_amount)), int(loan_amount),
                        step=1000, key=f"wi_{account_id}_loan")

    try:
        wi = api("POST", "/score", {
            "features": edited,
            "loan_amount_requested": float(wi_loan),
            "loan_term_months": int(loan_term),
            "history_days": meta["history_days"],
            "n_transactions_90d": meta["n_transactions_90d"],
            "borrower_id": account_id,
            "account_id": account_id,
            "application_date": application_date,
            "model": model_name,
        })
    except Exception as e:  # noqa: BLE001
        st.error(str(e))
    else:
        st.divider()
        a, b, c = st.columns(3)
        with a:
            st.markdown("**What-if decision**")
            st.markdown(decision_badge(wi["decision"], "1.2rem"), unsafe_allow_html=True)
        b.metric("P(default)", f"{wi['score']['probability_of_default']:.1%}",
                 f"{(wi['score']['probability_of_default'] - score['probability_of_default']) * 100:+.1f} pts",
                 delta_color="inverse")
        c.metric("Credit score", wi["score"]["credit_score"],
                 wi["score"]["credit_score"] - score["credit_score"])
        if wi["adverse_action"]:
            st.write("**Reasons that would appear on the notice:**")
            for r in [wi["adverse_action"]["primary_reason"], *wi["adverse_action"]["secondary_reasons"]]:
                st.write(f"- {r}")

# ── Model card tab ──────────────────────────────────────────────────────────
def _ci(m: dict, key: str) -> str:
    ci = m.get(key)
    return f"95% CI {ci[0]:.2f}–{ci[1]:.2f}" if ci else ""


with tabs[5]:
    if card.get("model_name") == "berka":
        st.info("Trained on **real loans** from the Berka (PKDD'99) Czech bank dataset: "
                f"{card['n_samples']} loans, {card['n_defaults']} defaults "
                f"({card['default_rate']:.1%}). Small sample, so read the confidence intervals.")
    else:
        st.error("This model is trained on **synthetic data** from four made-up personas. The "
                 "metrics show it can tell the generator's personas apart; they say nothing "
                 "about real repayment risk.")
    m = card["metrics"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("AUC", f"{m['auc']:.3f}", _ci(m, "auc_ci95"), delta_color="off")
    k2.metric("Gini", f"{m['gini']:.3f}")
    k3.metric("KS", f"{m['ks']:.3f}")
    k4.metric("Brier (calibrated)", f"{m['brier_calibrated']:.3f}",
              f"base rate alone: {m['brier_base_rate']:.3f}", delta_color="off",
              help="Lower is better. Comparing with the base-rate-only Brier shows how much "
                   "the model adds over predicting the average default rate for everyone.")
    k5.metric("Logistic-regression AUC", f"{m['baseline_logreg_auc']:.3f}",
              _ci(m, "baseline_logreg_auc_ci95"), delta_color="off",
              help="Simple baseline on the same features. If XGBoost does not beat it, "
                   "the extra complexity is not paying for itself.")
    pol = card.get("policy", {})
    st.caption(
        f"Model {card['model_version']}, trained {card['trained_at'][:10]}. "
        f"{card['evaluation']}: every metric uses predictions for borrowers the model had not "
        f"seen. {card['n_borrowers']} borrowers. Calibration: {card['calibration_method']}. "
        f"Policy: approve below {pol.get('approve_below')}, deny at {pol.get('deny_at_or_above')} "
        f"(approval rate {m.get('approval_rate_at_cutoff', float('nan')):.0%})."
    )
    oot = card.get("out_of_time")
    if oot:
        st.write(f"**Out-of-time check:** trained on {oot['n_train']} loans before "
                 f"{oot['train_before']}, tested on {oot['n_test']} later loans "
                 f"({oot['defaults_test']} defaults): AUC **{oot['auc']:.3f}**. {oot['caveat']}")

    left, right = st.columns(2)
    with left:
        cc = card["calibration_curve"]
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                       line=dict(dash="dot", color="#57606a")),
            go.Scatter(x=cc["raw"]["mean_predicted"], y=cc["raw"]["fraction_positive"],
                       mode="lines+markers", name="Raw model", line=dict(color="#b08800")),
            go.Scatter(x=cc["calibrated"]["mean_predicted"], y=cc["calibrated"]["fraction_positive"],
                       mode="lines+markers", name="Calibrated", line=dict(color="#0969da")),
        ])
        hi = max(0.05, max(cc["calibrated"]["mean_predicted"] + cc["calibrated"]["fraction_positive"]) * 1.1)
        fig.update_layout(title="Calibration (out-of-fold)", height=380,
                          xaxis=dict(title="Predicted P(default)", range=[0, min(1, hi)]),
                          yaxis=dict(title="Observed default rate", range=[0, min(1, hi)]),
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        roc = card["roc_curve"]
        fig = go.Figure([
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                       line=dict(dash="dot", color="#57606a")),
            go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", name=f"AUC {m['auc']:.3f}",
                       line=dict(color="#0969da")),
        ])
        fig.update_layout(title="ROC curve (out-of-fold)", height=380,
                          xaxis_title="False positive rate", yaxis_title="True positive rate",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Fairness audit")
    ba = card.get("bias_audit", {})
    for attr, res in ba.get("attributes", {}).items():
        st.markdown(f"**{attr.replace('_', ' ').title()}**")
        f1, f2 = st.columns(2)
        f1.metric("Demographic parity difference", f"{res['demographic_parity_difference']:.3f}",
                  "pass (< 0.20)" if res["passed_dp_threshold"] else "fail (≥ 0.20)", delta_color="off")
        f2.metric("Equalized odds difference", f"{res['equalized_odds_difference']:.3f}",
                  "pass (< 0.20)" if res["passed_eo_threshold"] else "fail (≥ 0.20)", delta_color="off")
        groups = pd.DataFrame(res["by_group"]).T.reset_index(names="Group")
        groups["n"] = groups["n"].astype(int)
        st.dataframe(groups.rename(columns={"approval_rate": "Approval rate",
                                            "default_rate": "Actual default rate"}),
                     hide_index=True)
    if ba.get("caveat"):
        st.caption(f"Measured at the approve cutoff P(default) < {ba['decision_cutoff']}. {ba['caveat']}")

    st.subheader("Monotonic constraints")
    mc = card["monotonic_constraints"]
    st.dataframe(pd.DataFrame({
        "Feature": [FEATURE_LABELS.get(k, k) for k in mc],
        "Constraint": [{1: "↑ raises risk", -1: "↑ lowers risk", 0: "unconstrained"}[v]
                       for v in mc.values()],
    }), hide_index=True, width="stretch")

    st.subheader("Known limitations")
    for lim in card.get("limitations", []):
        st.write(f"- {lim}")
