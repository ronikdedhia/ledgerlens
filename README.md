# LedgerLens

**Explainable cash-flow credit underwriting.** LedgerLens reads a
borrower's bank transactions, scores default risk with a monotonic
XGBoost model, explains every decision with SHAP, and writes the
plain-language adverse-action notice a denied applicant is owed. It has a
FastAPI service, a Streamlit UI, and two models: one on synthetic
personas and one on **682 real loans** from the Berka PKDD'99 bank
dataset.

```bash
scripts/setup.sh                       # venv, dependencies, data, both models
.venv/bin/streamlit run ui/app.py      # UI at http://localhost:8501
```

Headline result on real loans, scored by models that never saw them:
AUC **0.766** (95% CI 0.70–0.83). The riskiest fifth of applicants
defaulted at 32.8% and the safest fifth at 2.2%.

> This is a portfolio and research project, not a production lender. The
> regulatory features are designed around US ECOA / Regulation B and
> India's RBI Digital Lending Guidelines, but nothing here is legal advice
> or a compliance certification.

Based on and substantially reworked from
[madhv-menon/glassbox-underwriter](https://github.com/madhv-menon/glassbox-underwriter).

## Status and next steps

**Done:** real ISO 18245 MCCs; thin-file guardrail (`insufficient_data`);
calibration; out-of-fold evaluation with CIs and a logistic-regression
baseline; corrected regulatory claims; Berka real-loan model with an
out-of-time check and a fairness audit on real gender and age; Streamlit
UI (decision, transactions, cash flow, SHAP waterfall, what-if sliders,
model card); `/score`, `/models` and `/model-card` endpoints; NumPy 2
stack; one-command setup; 58 tests including headless UI tests.

**Open questions, roughly in priority order:**
1. **XGBoost vs logistic regression.** Logistic regression matches or
   beats XGBoost on both datasets (Berka 0.797 vs 0.766). Decide whether
   to make it the primary model, or justify XGBoost with more data.
2. **Berka fairness gaps.** Equalized odds difference is 0.201 for gender
   and 0.256 for age band. Find which error rate drives it and whether
   any feature acts as a stand-in for age.
3. **More real data.** Berka has no merchant detail, so the gambling and
   spending-category features are untested on real data. Candidates: a
   lender's own data, or another public dataset with transaction-level
   descriptors.
4. **Categorizer accuracy.** It is trained on a handful of seed phrases
   and leaves most unfamiliar descriptions as `other`. It needs a
   labelled set of real descriptors and a measured accuracy.
5. **Production basics:** authentication, rate limiting, audit log of
   decisions, PSI drift checks (training quantiles are already saved),
   Dockerfile and CI.

---

## Architecture

```
┌──────────────────┐     ┌───────────────────┐     ┌──────────────────┐
│  Open Banking /   │     │  Transaction       │     │  Feature          │
│  Account Aggreg.  │────▶│  Categorizer       │────▶│  Engineering      │
│  (raw payloads)   │     │  TF-IDF + LR       │     │  30/60/90-day     │
└──────────────────┘     │  + MCC heuristics  │     │  cash-flow signals│
                         └───────────────────┘     └────────┬─────────┘
                                                            │
                         ┌───────────────────┐              ▼
                         │  Adverse Action    │     ┌──────────────────┐
                         │  Report Generator  │◀────│  XGBoost Model   │
                         │  ECOA + RBI codes  │     │  Monotonic       │
                         └────────▲──────────┘     │  constraints     │
                                  │                └────────┬─────────┘
                                  │                         │
                         ┌────────┴──────────┐              ▼
                         │  SHAP Explainer    │     ┌──────────────────┐
                         │  (TreeExplainer)   │     │  Decision Engine  │
                         └───────────────────┘     │  approve/review/  │
                                                   │  deny             │
                                                   └──────────────────┘
```

### Pipeline

1. **Categorizer** (`src/categorizer.py`) — TF-IDF + Logistic Regression classifier trained on messy bank narrator strings. Falls back to MCC lookup and keyword heuristics. Handles inconsistent casing, embedded store numbers, and processor prefixes.

2. **Feature Engineering** (`src/feature_engineering.py`) — Computes 18 features across rolling 30/60/90-day windows anchored to the application date:
   - Income / expense totals per window
   - Income volatility (coefficient of variation of daily income)
   - Expense-to-income ratio
   - Net cash flow (90d)
   - Gambling & cash-advance activity counts/amounts
   - Overdraft proxies (negative `balance_after`)
   - Average / minimum balance
   - Income-day frequency

3. **Model** (`src/train_model.py`) — XGBoost classifier with **monotonic constraints** enforced at training:
   - Higher expense ratio / gambling spend / volatility → higher P(default)
   - Higher income / balance / net cash flow → lower P(default)
   - Two models, served side by side:
     - **synthetic**: 4 generated borrower personas (stable salaried, irregular freelancer, over-indebted, gambling-risk).
     - **berka**: 682 **real loans** with known repayment outcomes from the Berka PKDD'99 Czech bank dataset (`src/berka.py`). See [Real data: Berka](#real-data-berka).
   - Evaluated with **5-fold out-of-fold predictions grouped by borrower**, with bootstrap 95% CIs, against a **logistic-regression baseline** on the same features.
   - **Calibrated** on the out-of-fold predictions: isotonic for synthetic, Platt (sigmoid) for Berka's small sample. Both maps are monotone, so calibration keeps the monotonic guarantees.

4. **Fairness Audit** — Fairlearn runs demographic parity & equalized odds checks at each model's real approve cutoff. Berka uses the account owner's real gender and age band; synthetic uses random groups. Sensitive attributes are used **only** for auditing, never as model features.

5. **XAI** (`src/adverse_action.py`) — SHAP TreeExplainer produces per-feature contributions. A deterministic mapper translates top positive SHAP features into regulatory reason codes — **but only if the actual feature value is in the adverse region** (threshold-gated, preventing spurious reasons).

6. **Adverse Action Report** — On denial, generates a report with:
   - Primary + secondary reasons in plain language
   - Internal reason codes for audit logs. Reg B requires the plain-language reasons, not codes, and RBI does not publish reason codes. The `DLG-xx` categories are this project's own.
   - Credit score & probability of default

### Decision thresholds

Each model ships its decision policy in `training_metadata.json`; the API
applies it. Cutoffs are on calibrated P(default).

| Policy | synthetic | berka |
|---|---|---|
| Approved | P < 0.35 | P < 0.15 |
| Manual review | 0.35 ≤ P < 0.60 | 0.15 ≤ P < 0.40 |
| Denied (+ report) | P ≥ 0.60 | P ≥ 0.40 |
| Thin file: min history | 60 days | 60 days |
| Thin file: min transactions, 90d / 30d | 20 / 10 | 10 / 3 |

Berka's cutoffs sit lower because its base default rate is 11%, and its
density rules are lower because those accounts average about seven
transactions a month. Both policies are illustrative.

**Thin-file guardrail:** below the minimum history or transaction counts,
the engine returns `insufficient_data` instead of a decision. The reasons are listed in
`metadata.insufficient_data_reasons`. Under Reg B this is a notice of
incompleteness (§1002.9(c)), not an adverse action.

MCCs are real ISO 18245 codes (for example 5541 = service station,
6513 = rentals, 7995 = betting). They are only used on debits, because
incoming credits carry no merchant code. Credits are categorised from
the description.

After scoring, an **affordability gate** uses the requested loan: the
estimated EMI (amortising payment at an assumed 12% p.a. — the request
carries no rate) is compared with estimated monthly income. EMI/income
> 0.75 denies regardless of model score (adverse-action reason 41);
> 0.50 demotes an approval to manual review. Declared income is
cross-checked against computed income and flagged in `metadata`.
Slash dates are read **DD/MM first** (`05/06/2026` = 5 June); a first
component ≤ 12 with day > 12 still falls back to MM/DD.

---

## Streamlit UI

```bash
streamlit run ui/app.py
```

The UI runs the FastAPI app in-process by default, so no separate server
is needed. To point it at a running API instead, set
`LEDGERLENS_API_URL=http://localhost:8000`.

| Tab | Shows |
|---|---|
| Decision | Decision, credit score, calibrated P(default), EMI/income, thin-file reasons, and the adverse-action notice with a download button |
| Transactions | Every transaction with its assigned category, filterable, plus spend by category |
| Cash flow | Daily closing balance with gambling and cash-advance events marked; monthly income vs expenses |
| Explanation | SHAP waterfall for this applicant and the features that triggered adverse reasons |
| What-if | Sliders for key features and the loan amount, re-scored live through `POST /score` |
| Model card | AUC, Gini, KS, Brier, baseline comparison, calibration and ROC curves, fairness audit, constraints, limitations |

Pick a synthetic borrower by persona, a **real Berka loan** (filter by
actual outcome; the UI shows what really happened next to the model's
decision, plus the out-of-fold score from a model that never saw that
loan), or upload a statement and choose which model scores it. CSV columns are
`date, description, amount`, with optional `mcc, balance_after`.
`examples/sample_statement.csv` is a ready-made example.

## Media

![Underwriting pipeline architecture](media/architecture.png)

![Real loans: default rate by predicted risk band](media/berka_outcomes.png)

![ROC on unseen borrowers](media/roc_curve.png)

![API decisions by borrower persona](media/persona_decisions.png)

![Fairness audit](media/fairness_audit.png)

Every chart is computed from the trained models and data. Regenerate:

```bash
python media/generate_media.py
```

---

## Setup

### One command

```bash
scripts/setup.sh              # venv, dependencies, data, both models
scripts/setup.sh --no-berka   # skip the Berka download
```

This needs Python 3.10+ (override with `PYTHON=/path/to/python3.12`).
It creates `.venv`, installs `requirements.txt`, applies the macOS
OpenMP fix if needed, generates synthetic data, downloads Berka, and
trains both models. On a fresh copy it reproduces the metrics below
exactly.

> **macOS and OpenMP:** XGBoost needs `libomp`. `brew install libomp` is
> the standard fix. Without Homebrew, `scripts/fix_macos_libomp.sh`
> (run automatically by `setup.sh`) points XGBoost at the copy of libomp
> that ships with scikit-learn. Re-run it after reinstalling xgboost.

### Step by step

```bash
pip install -r requirements.txt
python data/generate_synthetic_data.py              # → data/synthetic_transactions.json
python -m src.train_model                           # → models/
python -m src.berka download                        # → data/berka/ (18 MB, SHA-256 checked)
python -m src.train_model --dataset berka           # → models/berka/
```

Each model directory holds `xgboost_model.joblib`, `calibrator.joblib`,
`shap_explainer.pkl`, `feature_names.json` and `training_metadata.json`
(the model card served at `/model-card`).

### Verified results

5-fold out-of-fold predictions grouped by borrower; 95% CIs from 1,000
bootstrap resamples of borrowers.

| Metric | synthetic | berka (real loans) |
|---|---|---|
| Samples / borrowers / defaults | 1,400 / 200 / 784 | 682 / 682 / 76 (11.1%) |
| AUC (95% CI) | 0.970 (0.950–0.986) | **0.766 (0.701–0.826)** |
| Logistic-regression baseline AUC | 0.967 (0.947–0.986) | 0.797 (0.734–0.855) |
| Gini / KS | 0.940 / 0.884 | 0.533 / 0.440 |
| Brier, calibrated (base rate alone) | 0.050 (0.246) | 0.083 (0.099) |
| Out-of-time AUC (train < 1997, test ≥ 1997) | n/a | 0.792 (354 loans, 30 defaults) |
| Approval rate at the approve cutoff | n/a | 81.4% (5.9% of approved loans defaulted vs 11.1% overall) |
| Fairness: DP / EO difference | 0.003 / 0.028 (random groups) | gender 0.005 / **0.201**; age band 0.055 / **0.256** |

**What these show:**
- The synthetic AUC only measures how well the model separates the
  generator's personas.
- On real loans the model ranks risk usefully. The riskiest fifth of
  applicants defaulted at 32.8%, the safest fifth at 2.2%
  (`media/berka_outcomes.png`).
- **Logistic regression is at least as good as XGBoost on both
  datasets.** The confidence intervals overlap, but nothing here
  justifies the more complex model. With 76 defaults, a simple model is
  the honest default.
- On Berka the **equalized odds difference exceeds 0.20** for gender
  (just) and age band. Demographic parity is close, but error rates
  differ between groups. Group sizes are 208–348 loans with roughly 23–41
  defaults each, so these gaps are uncertain. They would still need
  investigating before any real use.

End-to-end decisions through the API (synthetic model, 10 borrowers per
persona, ₹12,000 / 12-month loan, `python -m scripts.persona_check`):
stable_salaried 10/10 approved · over_indebted 10/10 denied ·
gambling_risk 10/10 denied · irregular_freelancer 10/10 approved.

> Windows note: if `python` points to Python 2.7 on your machine, use
> `py -3.12` (Windows) or `python3` (Linux/macOS) for all commands.

### Run the API

```bash
python -m uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at `http://localhost:8000/docs` (Swagger UI).

### Run tests

```bash
python -m pytest tests -v   # pipeline, API, Berka, upload parser, headless UI tests
```

---

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model_loaded": true,
  "explainer_loaded": true,
  "model_version": "1.1.0"
}
```

### `GET /models`

The loaded models, each with its data source, decision policy and AUC.

### `GET /model-card?model=berka`

Training metrics, calibration and ROC curves, fairness audit, feature
distribution stats and limitations for one model (the contents of its
`training_metadata.json`). Defaults to `synthetic`.

Both `/underwrite` and `/score` take an optional `"model"` field
(`"synthetic"` by default, or `"berka"`).

### `POST /score`

What-if scoring on a feature vector instead of raw transactions. It uses
the same model, calibration, affordability gate, thin-file guardrail and
adverse-action mapping as `/underwrite`. The UI's sliders use it.

### `POST /underwrite`

```bash
curl -X POST http://localhost:8000/underwrite \
  -H "Content-Type: application/json" \
  -d @- <<'EOF'
{
  "borrower_id": "borrower_001",
  "account_id": "acc_001",
  "loan_amount_requested": 10000,
  "loan_term_months": 12,
  "monthly_income_declared": 3500,
  "transactions": [
    {
      "transaction_id": "txn_001",
      "account_id": "acc_001",
      "raw_date": "2026-09-15",
      "description": "PAYROLL ACME CORP",
      "amount": 3500.00,
      "direction": "credit",
      "mcc": null,
      "balance_after": 5200.00
    },
    {
      "transaction_id": "txn_002",
      "account_id": "acc_001",
      "raw_date": "2026-09-18",
      "description": "SHELL GAS #482",
      "amount": -45.00,
      "direction": "debit",
      "mcc": 5541,
      "balance_after": 5155.00
    },
    {
      "transaction_id": "txn_003",
      "account_id": "acc_001",
      "raw_date": "2026-09-20",
      "description": "GROCERY STORE #123",
      "amount": -180.00,
      "direction": "debit",
      "mcc": 5411,
      "balance_after": 4975.00
    }
  ]
}
EOF
```

**Response (measured from this payload; abbreviated).** Three
transactions over five days is too little to underwrite, so the engine
refuses to score it:

```json
{
  "decision": "insufficient_data",
  "adverse_action": null,
  "metadata": {
    "insufficient_data_reasons": [
      "Only 5 days of transaction history; at least 60 are required.",
      "Only 3 transactions in the last 90 days; at least 20 are required.",
      "Only 3 transactions in the last 30 days; at least 10 are required."
    ]
  }
}
```

With a full statement such as `examples/sample_statement.csv` (183 days,
358 transactions) the response carries a decision, score, SHAP
explanations, `categorized_transactions`, and on denial an adverse-action
report:

**Denied response includes adverse action report:**

```json
{
  "decision": "denied",
  "adverse_action": {
    "borrower_id": "borrower_001",
    "decision": "denied",
    "credit_score": 410,
    "probability_of_default": 0.82,
    "primary_reason": "Your recent expenses represent a high proportion of your income...",
    "secondary_reasons": ["We detected recent gambling-related merchant transactions..."],
    "ecoa_reason_codes": ["36", "33"],
    "rbi_reason_codes": ["DLG-01", "DLG-03"],
    "explanation_summary": "Your application was declined. The principal reason was: ..."
  }
}
```

---

## Project Structure

```
ledgerlens/
├── README.md
├── requirements.txt
├── data/
│   ├── generate_synthetic_data.py   # 4-persona synthetic transaction generator
│   ├── synthetic_transactions.json  # (generated)
│   └── synthetic_summary.json       # (generated)
├── models/                          # (created during training)
│   ├── berka/                       # same files for the Berka model, + oof_predictions.csv
│   ├── xgboost_model.joblib
│   ├── calibrator.joblib
│   ├── shap_explainer.pkl
│   ├── feature_names.json
│   └── training_metadata.json
├── src/
│   ├── __init__.py
│   ├── schemas.py                   # Pydantic models (requests, responses, features)
│   ├── categorizer.py               # TF-IDF + LR narrator classifier
│   ├── feature_engineering.py       # 30/60/90-day cash-flow features
│   ├── train_model.py               # XGBoost + Fairlearn audit + SHAP
│   ├── adverse_action.py            # SHAP → ECOA/RBI reason code mapper
│   ├── berka.py                     # Berka download, loan labels, pre-loan applications
│   ├── calibration.py               # isotonic / Platt calibration
│   └── api.py                       # FastAPI: /underwrite, /score, /model-card, /models, /health
├── ui/
│   ├── app.py                       # Streamlit UI
│   └── statement.py                 # CSV/JSON statement upload parser
├── examples/
│   └── sample_statement.csv         # Uploadable sample statement
├── scripts/
│   ├── setup.sh                     # One-command setup
│   ├── fix_macos_libomp.sh          # XGBoost OpenMP fix without Homebrew
│   ├── persona_check.py             # End-to-end decisions per persona
│   └── berka_summary.py             # Berka SHAP importance and decision table
└── tests/
    ├── test_pipeline.py             # Feature math, edge cases, determinism, API
    ├── test_berka.py                # Berka labels, no look-ahead, berka model via API
    ├── test_statement_upload.py     # Upload parser
    └── test_ui.py                   # Headless Streamlit tests (AppTest)
```

---

## Regulatory Notes

### ECOA / Regulation B (US)
- Adverse action notices are generated on every denial (§1002.9(a)(2)).
- Reasons reflect the principal factors influencing the decision, ranked by SHAP magnitude.
- Capped at 4 reasons; the Reg B commentary notes more than four is unlikely to help the applicant.
- Reg B requires a statement of specific reasons in plain language (§1002.9(b)(2)). The numeric codes are internal identifiers for audit logs; no regulator issues them.
- Thin files get `insufficient_data` (a notice of incompleteness, §1002.9(c)) rather than a denial.

### RBI Digital Lending Guidelines (India)
- Declined applicants get a plain-language explanation as a transparency practice.
- `DLG-01` to `DLG-07` are this project's own disclosure categories. **They are not RBI codes**; RBI does not publish rejection reason codes.
- Sensitive attributes are audited via Fairlearn but never used as model inputs (fair lending).

### Fairness
- Fairlearn demographic parity & equalized odds audits run at training time.
- Threshold: difference < 0.20 (configurable).
- Measured at the API's real approve cutoff (0.35), not an arbitrary 0.5.
- Per-group approval rates are persisted in `training_metadata.json`.
- The audit groups are synthetic, so a pass shows the audit runs, not that the model is fair.

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| Monotonic constraints in XGBoost | Regulatory defensibility — risk must increase monotonically with adverse signals. Prevents nonsensical model behaviour on out-of-distribution inputs. |
| Threshold-gated reason mapping | A feature only becomes an adverse reason if its value is actually in the adverse region. Eliminates spurious reason codes from statistical noise. |
| Deterministic SHAP→reason mapping | Same inputs → same codes. No LLM paraphrasing in the regulatory path. Auditable and reproducible. |
| TF-IDF + Logistic Regression for categorizer | Interpretable, fast, robust to messy bank strings. Character n-grams could be added for abbreviation handling. |
| Features anchored to application date | Rolling windows are backward-looking from the latest transaction. No look-ahead leakage. |
| Conservative defaults for sparse data | Empty transaction sets produce maximum-risk features (volatility=1.0, expense_ratio=5.0) rather than crashing. The model will correctly assign high risk. |

---

## Limitations & Production Roadmap

- **Training data** — Berka gives real outcomes, but it is small (76 defaults), about 30 years old and Czech, and has no merchant detail, so gambling and most spending categories never appear. The Berka model leans on balances, expenses and transaction counts (top mean |SHAP|: min balance, average balance, number of distinct transaction types). A real deployment needs the lender's own repayment outcomes.
- **Categorizer training** — In production, train on the lender's actual transaction descriptors with human-labelled categories.
- **Calibration** — Done, on out-of-fold predictions (isotonic for synthetic, Platt for Berka). Berka's Brier score of 0.083 beats the base-rate-only 0.099, but only modestly.
- **Reject inference** — Lenders only observe repayment for approved loans, which biases training data. Berka contains only granted loans, so this cannot be addressed with it.
- **Running loans** — 448 of Berka's 682 loans were still running (status C/D) when the data was cut, so some "good" loans may later have defaulted.
- **Drift monitoring** — Track feature distributions and SHAP stability over time. Training-set feature quantiles are saved in `training_metadata.json` as a PSI baseline.
- **Consent & privacy** — Integrate Account Aggregator consent artifacts (FIU/FIP flow) and data-retention policies per DPDP Act / GLBA.
- **Model risk management** — SR 11-7 / RBI model governance: validation, challenger models, periodic re-training.
