#!/usr/bin/env python3
"""
Generate LinkedIn/GitHub media assets for LedgerLens.

Outputs (PNG, 200 dpi) into this directory:
  architecture.png          pipeline diagram
  persona_decisions.png     API decision counts per synthetic persona (live)
  fairness_audit.png        Fairlearn DP/EO differences vs 0.20 threshold, per model
  roc_curve.png             out-of-fold ROC for each trained model
  berka_outcomes.png        real default rate by predicted-risk band (Berka)
  shap_explanations.png     top SHAP drivers for a denied applicant
  api_approved.png          terminal-style card: approved response
  api_denied.png            terminal-style card: affordability-gate denial
  api_insufficient.png      terminal-style card: thin-file refusal

Every number is computed from the trained models in models/ and the data
in data/. A chart whose inputs are missing is skipped with a note.

Run:  python media/generate_media.py
"""

from __future__ import annotations

import json
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

MEDIA_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MEDIA_DIR.parent

import sys  # noqa: E402
sys.path.insert(0, str(PROJECT_ROOT))  # so `src` imports work from media/
MODELS_DIR = PROJECT_ROOT / "models"
BERKA_MODEL_DIR = MODELS_DIR / "berka"
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_transactions.json"

# ── Validation-palette constants (dataviz reference palette, light mode) ────
INK = "#191919"
SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"
BLUE = "#257de0"        # categorical slot 1 / diverging negative pole
RED = "#ec4647"         # categorical slot 8 / diverging positive pole
GOOD = "#0aac23"        # status: good
WARNING = "#fbb315"     # status: warning
CRITICAL = "#dc3c3d"    # status: critical
SURFACE_DARK = "#191919"
INK_DARK = "#efefef"
INK_DARK_SEC = "#9c9c9c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECONDARY,
    "xtick.color": SECONDARY,
    "ytick.color": INK,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def _clean(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _save(fig, name, dark=False):
    path = MEDIA_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight",
                facecolor=SURFACE_DARK if dark else "white")
    plt.close(fig)
    print(f"[OK] {path.name}")
    return path


# ── 1. Persona decisions (status palette + direct labels, never colour alone)
def chart_persona_decisions():
    from scripts.persona_check import persona_decisions

    counts = persona_decisions(per_persona=10, loan=12000)
    names = [("stable_salaried", "Stable salaried"), ("irregular_freelancer", "Irregular freelancer"),
             ("gambling_risk", "Gambling-risk"), ("over_indebted", "Over-indebted")]
    data = [(label, {k: counts[key].get(k, 0) for k in ("approved", "manual_review", "denied")})
            for key, label in names]
    styles = {
        "approved": (GOOD, "Approved", "white"),
        "manual_review": (WARNING, "Manual review", INK),
        "denied": (CRITICAL, "Denied", "white"),
    }
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = range(len(data))[::-1]
    for yi, (persona, counts) in zip(y, data):
        left = 0
        for key in ("approved", "manual_review", "denied"):
            n = counts[key]
            if n == 0:
                continue
            colour, _, label_colour = styles[key]
            ax.barh(yi, n, left=left, height=0.58, color=colour,
                    edgecolor="white", linewidth=2)
            ax.text(left + n / 2, yi, str(n), ha="center", va="center",
                    fontsize=12, fontweight="bold", color=label_colour)
            left += n
    handles = [plt.Rectangle((0, 0), 1, 1, color=styles[k][0]) for k in styles]
    ax.legend(handles, [styles[k][1] for k in styles], loc="lower center",
              bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, fontsize=11)
    ax.set_yticks(list(y), [d[0] for d in data], fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Borrowers (of 10 per persona)", fontsize=11)
    ax.set_title("API decisions by borrower persona", fontsize=16,
                 fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.045, "Synthetic model and data · 12,000 loan over 12 months · computed live via POST /underwrite",
            transform=ax.transAxes, fontsize=10.5, color=SECONDARY)
    _clean(ax, grid_axis="x")
    return _save(fig, "persona_decisions.png")


# ── 2. Fairness audit vs threshold ───────────────────────────────────────────
def _metadata(directory: Path) -> dict | None:
    path = directory / "training_metadata.json"
    return json.loads(path.read_text()) if path.exists() else None


def chart_fairness():
    rows = []
    for label, directory in (("Synthetic", MODELS_DIR), ("Berka (real)", BERKA_MODEL_DIR)):
        meta = _metadata(directory)
        if not meta:
            continue
        for attr, res in meta["bias_audit"].get("attributes", {}).items():
            name = {"audit_group": "synthetic group", "age_band": "age band"}.get(attr, attr)
            rows.append((f"{label}\n{name}", res["demographic_parity_difference"],
                         res["equalized_odds_difference"]))
    if not rows:
        raise FileNotFoundError("no training_metadata.json found")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = range(len(rows))
    w = 0.36
    dp_bars = ax.bar([x - w / 2 for x in xs], [r[1] for r in rows], width=w, color=BLUE, label="Demographic parity diff.")
    eo_bars = ax.bar([x + w / 2 for x in xs], [r[2] for r in rows], width=w, color="#9cc3f0", label="Equalized odds diff.")
    for bar in [*dp_bars, *eo_bars]:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center",
                fontsize=10.5, fontweight="bold", color=CRITICAL if v >= 0.20 else INK)
    ax.axhline(0.20, color=CRITICAL, linestyle="--", linewidth=1.6)
    ax.text(-0.45, 0.207, "threshold 0.20", color=CRITICAL, fontsize=10.5,
            fontweight="bold", ha="left")
    ax.set_xticks(list(xs), [r[0] for r in rows], fontsize=10.5)
    ax.set_ylim(0, max(0.3, max(max(r[1], r[2]) for r in rows) + 0.05))
    ax.set_ylabel("Difference (lower is fairer)", fontsize=11)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("Fairness audit: Fairlearn, out-of-fold, at each model's approve cutoff",
                 fontsize=14, fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.04, "Synthetic groups are random by design. Berka groups are real owner gender and age; "
                     "group sizes are small.", transform=ax.transAxes, fontsize=9.5, color=SECONDARY)
    _clean(ax, grid_axis="y")
    return _save(fig, "fairness_audit.png")


# ── 3. Architecture diagram ──────────────────────────────────────────────────
def chart_architecture():
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
    boxes = [
        ("Bank\ntransactions", "Open Banking / AA payloads"),
        ("Categorizer", "TF-IDF + LR · MCC · keywords"),
        ("Cash-flow\nfeatures", "18 signals · 30/60/90-day windows"),
        ("XGBoost\nscorer", "monotonic constraints · calibrated"),
        ("SHAP + policy\ngates", "EMI gate · thin-file check"),
        ("Decision +\nreport", "approve · review · deny · thin-file refusal"),
    ]
    w, h, gap, y0 = 1.85, 1.5, 0.14, 1.35
    x = 0.12
    for i, (title, sub) in enumerate(boxes):
        face = BLUE if i in (0, 5) else "#eef4fc"
        tcol = "white" if i in (0, 5) else INK
        scol = "#d6e6fb" if i in (0, 5) else SECONDARY
        box = FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                             facecolor=face, edgecolor=BASELINE, linewidth=1.2)
        ax.add_patch(box)
        wrapped = "\n".join(textwrap.wrap(sub, 20))
        ax.text(x + w / 2, y0 + h - 0.38, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color=tcol, linespacing=1.25)
        ax.text(x + w / 2, y0 + h / 2 - 0.28, wrapped, ha="center", va="center",
                fontsize=9, color=scol, linespacing=1.35)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y0 + h / 2),
                                         (x + w + gap - 0.02, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=16,
                                         color=SECONDARY, linewidth=1.6))
        x += w + gap
    # audit side-note under the scorer
    ax.text(6.0, 0.95, "Fairlearn bias audit at training time (sensitive attribute never a model feature)",
            ha="center", fontsize=10.5, style="italic", color=SECONDARY)
    ax.annotate("", xy=(6.9, y0), xytext=(6.9, 1.12),
                arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.2,
                                linestyle="--", shrinkA=0, shrinkB=0))
    ax.set_title("LedgerLens — underwriting pipeline", fontsize=16,
                 fontweight="bold", loc="left", color=INK, pad=14)
    ax.text(0.12, 0.25, "FastAPI: POST /underwrite · POST /score · GET /model-card · GET /models\n"
                        "Models: synthetic personas, Berka real loans · Streamlit UI",
             fontsize=10.5, color=SECONDARY)
    return _save(fig, "architecture.png")


# ── Helpers needing trained artifacts ────────────────────────────────────────
def _load_testclient():
    from fastapi.testclient import TestClient
    from src.api import app
    return TestClient(app)


def _sample_payload(prefix: str, loan: float = 12000, days: int = 120):
    """The last ``days`` of history for the first borrower of a persona."""
    from datetime import date, timedelta

    txns_all = json.loads(DATA_PATH.read_text())["transactions"]
    by_acct = defaultdict(list)
    for t in txns_all:
        by_acct[t["account_id"]].append(t)
    acct = sorted(a for a in by_acct if a.startswith(prefix))[0]
    mine = sorted(by_acct[acct], key=lambda x: x["date"])
    cutoff = (date.fromisoformat(mine[-1]["date"]) - timedelta(days=days)).isoformat()
    mine = [t for t in mine if t["date"] > cutoff]
    return acct, {
        "borrower_id": acct, "account_id": acct,
        "loan_amount_requested": loan, "loan_term_months": 12,
        "transactions": [{
            "transaction_id": t["id"] + str(i), "account_id": t["account_id"],
            "raw_date": t["date"], "description": t["description"],
            "amount": t["amount"],
            "direction": "credit" if t["amount"] >= 0 else "debit",
            "mcc": t["mcc"], "balance_after": t["balance_after"],
        } for i, t in enumerate(mine)],
    }


def _gambling_payload():
    return _sample_payload("acc_gambling_risk")


def chart_shap():
    acct, payload = _gambling_payload()
    with _load_testclient() as client:
        resp = client.post("/underwrite", json=payload).json()
    top = sorted(resp["explanations"], key=lambda e: -abs(e["shap_value"]))[:10][::-1]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for yi, e in enumerate(top):
        colour = RED if e["shap_value"] > 0 else BLUE
        ax.barh(yi, e["shap_value"], height=0.62, color=colour,
                edgecolor="white", linewidth=1.5)
        va_x = e["shap_value"] + (0.08 if e["shap_value"] >= 0 else -0.08)
        ha = "left" if e["shap_value"] >= 0 else "right"
        ax.text(va_x, yi, f"{e['shap_value']:+.2f}", va="center", ha=ha,
                fontsize=10.5, fontweight="bold", color=INK)
    ax.axvline(0, color=INK, linewidth=1.2)
    ax.set_yticks(range(len(top)), [e["feature"] for e in top], fontsize=11)
    ax.set_xlabel("SHAP value (risk-increasing →  ·  ← protective)", fontsize=11)
    ax.set_title("Why this applicant was denied — top SHAP drivers", fontsize=15,
                 fontweight="bold", loc="left", color=INK, pad=24)
    ax.text(0, 1.045,
            f"{acct} · decision={resp['decision']} · P(default)={resp['score']['probability_of_default']:.2f} "
            f"· score={resp['score']['credit_score']}",
            transform=ax.transAxes, fontsize=10.5, color=SECONDARY)
    vals = [e["shap_value"] for e in top]
    ax.set_xlim(min(vals) - 0.45, max(vals) * 1.22)
    _clean(ax, grid_axis="x")
    return _save(fig, "shap_explanations.png")


def chart_roc():
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    ax.plot([0, 1], [0, 1], color=SECONDARY, linestyle="--", linewidth=1.4)
    drawn = 0
    for label, directory, colour in (("Synthetic", MODELS_DIR, BLUE), ("Berka (real)", BERKA_MODEL_DIR, RED)):
        meta = _metadata(directory)
        if not meta:
            continue
        m, roc = meta["metrics"], meta["roc_curve"]
        lo, hi = m["auc_ci95"]
        ax.plot(roc["fpr"], roc["tpr"], color=colour, linewidth=2.4,
                label=f"{label}: AUC {m['auc']:.3f} (95% CI {lo:.2f}–{hi:.2f})")
        drawn += 1
    if not drawn:
        plt.close(fig)
        raise FileNotFoundError("no training_metadata.json found")
    ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    ax.set_xlabel("False positive rate", fontsize=11)
    ax.set_ylabel("True positive rate", fontsize=11)
    ax.set_title("ROC on unseen borrowers (5-fold out-of-fold)", fontsize=15,
                 fontweight="bold", loc="left", color=INK, pad=22)
    ax.text(0, 1.03, "Synthetic AUC measures persona separation; Berka AUC measures real defaults.",
            transform=ax.transAxes, fontsize=9.5, color=SECONDARY)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    _clean(ax, grid_axis="both")
    return _save(fig, "roc_curve.png")


def chart_berka_outcomes():
    """Actual default rate by out-of-fold predicted-risk band (real loans)."""
    import pandas as pd

    path = BERKA_MODEL_DIR / "oof_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    oof = pd.read_csv(path)
    meta = _metadata(BERKA_MODEL_DIR) or {}
    oof["band"] = pd.qcut(oof["oof_pd"].rank(method="first"), 5,
                          labels=["Lowest", "Low", "Middle", "High", "Highest"])
    g = oof.groupby("band", observed=True).agg(rate=("label", "mean"), n=("label", "size"),
                                               bad=("label", "sum"), pd=("oof_pd", "mean"))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colours = [GOOD, "#7fcf8b", WARNING, "#ef8a5a", CRITICAL]
    bars = ax.bar(g.index.astype(str), g["rate"], color=colours, width=0.6)
    for bar, (_, r) in zip(bars, g.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, r["rate"] + 0.006,
                f"{r['rate']:.1%}\n{int(r['bad'])}/{int(r['n'])} loans", ha="center",
                fontsize=10.5, fontweight="bold", color=INK)
    base = oof["label"].mean()
    ax.axhline(base, color=SECONDARY, linestyle="--", linewidth=1.3)
    ax.text(-0.45, base + 0.006, f"average {base:.1%}", ha="left", fontsize=10, color=SECONDARY)
    ax.set_ylim(0, g["rate"].max() * 1.35)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Predicted risk band (quintiles of out-of-fold P(default))", fontsize=11)
    ax.set_ylabel("Actual default rate", fontsize=11)
    ax.set_title("Real loans: does predicted risk match what happened?", fontsize=15,
                 fontweight="bold", loc="left", color=INK, pad=22)
    auc = meta.get("metrics", {}).get("auc")
    ax.text(0, 1.03, f"Berka PKDD'99 · {len(oof)} loans · each loan scored by a model that never saw it"
                     + (f" · AUC {auc:.3f}" if auc else ""),
            transform=ax.transAxes, fontsize=9.5, color=SECONDARY)
    _clean(ax, grid_axis="y")
    return _save(fig, "berka_outcomes.png")


README_PAYLOAD = {
    "borrower_id": "borrower_001", "account_id": "acc_001",
    "loan_amount_requested": 10000, "loan_term_months": 12,
    "monthly_income_declared": 3500,
    "transactions": [
        {"transaction_id": "txn_001", "account_id": "acc_001", "raw_date": "2026-09-15",
         "description": "PAYROLL ACME CORP", "amount": 3500.00, "direction": "credit",
         "mcc": None, "balance_after": 5200.00},
        {"transaction_id": "txn_002", "account_id": "acc_001", "raw_date": "2026-09-18",
         "description": "SHELL GAS #482", "amount": -45.00, "direction": "debit",
         "mcc": 5541, "balance_after": 5155.00},
        {"transaction_id": "txn_003", "account_id": "acc_001", "raw_date": "2026-09-20",
         "description": "GROCERY STORE #123", "amount": -180.00, "direction": "debit",
         "mcc": 5411, "balance_after": 4975.00},
    ],
}


def _terminal_card(lines, filename, title):
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.patch.set_facecolor(SURFACE_DARK)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")
    for i, (dx) in enumerate([0.35, 0.75, 1.15]):
        ax.add_patch(plt.Circle((dx, 5.05), 0.09,
                                color=[CRITICAL, WARNING, GOOD][i], clip_on=False))
    ax.text(1.5, 5.05, title, fontsize=12, color=INK_DARK_SEC, va="center")
    y = 4.62
    for text, colour, bold in lines:
        ax.text(0.35, y, text, fontsize=11.5, family="monospace",
                color=colour, fontweight="bold" if bold else "normal", va="top")
        y -= 0.34
    return _save(fig, filename, dark=True)


def chart_api_cards():
    _, good = _sample_payload("acc_stable_salaried")
    huge = json.loads(json.dumps(good))
    huge["loan_amount_requested"] = 5_000_000
    with _load_testclient() as client:
        ok = client.post("/underwrite", json=good).json()
        denied = client.post("/underwrite", json=huge).json()
        thin = client.post("/underwrite", json=README_PAYLOAD).json()

    colour = {"approved": GOOD, "manual_review": WARNING, "denied": CRITICAL,
              "insufficient_data": INK_DARK_SEC}

    def lines_for(resp, loan, n_txns):
        m = resp["metadata"]
        out = [
            (f"$ curl -X POST localhost:8000/underwrite  # {n_txns} txns, loan={loan:,}", INK_DARK_SEC, False),
            ("{", INK_DARK, False),
            (f'  "decision": "{resp["decision"]}",', colour.get(resp["decision"], INK_DARK), True),
        ]
        if resp["decision"] == "insufficient_data":
            out.append(('  "insufficient_data_reasons": [', INK_DARK, False))
            for r in m["insufficient_data_reasons"]:
                out.append((f'    "{r}"', INK_DARK_SEC, False))
            out.append(("  ],", INK_DARK, False))
        else:
            out += [
                (f'  "probability_of_default": {resp["score"]["probability_of_default"]:.4f},', INK_DARK, False),
                (f'  "credit_score": {resp["score"]["credit_score"]},', INK_DARK, False),
                (f'  "emi_to_income_ratio": {m["emi_to_income_ratio"]:.2f},', INK_DARK, False),
            ]
        if resp.get("adverse_action"):
            aa = resp["adverse_action"]
            out.append((f'  "reason_codes": {aa["ecoa_reason_codes"]},', INK_DARK, False))
            for chunk in textwrap.wrap(f'"primary_reason": "{aa["primary_reason"]}"', 78):
                out.append((f"  {chunk}", INK_DARK_SEC, False))
        else:
            out.append(('  "adverse_action": null', INK_DARK, False))
        out.append(("}", INK_DARK, False))
        return out

    n = len(good["transactions"])
    _terminal_card(lines_for(ok, 12000, n), "api_approved.png",
                   f"LedgerLens: {ok['decision'].replace('_', ' ')} application")
    _terminal_card(lines_for(denied, 5_000_000, n), "api_denied.png",
                   "LedgerLens: denied by affordability gate (reason 41)")
    _terminal_card(lines_for(thin, 10000, 3), "api_insufficient.png",
                   "LedgerLens: thin file, refused to score")


def main():
    chart_architecture()
    have_model = (MODELS_DIR / "xgboost_model.joblib").exists()
    have_data = DATA_PATH.exists()
    for name, fn, needed in [
        ("persona_decisions.png", chart_persona_decisions, have_model and have_data),
        ("fairness_audit.png", chart_fairness, True),
        ("roc_curve.png", chart_roc, True),
        ("berka_outcomes.png", chart_berka_outcomes, True),
        ("shap_explanations.png", chart_shap, have_model and have_data),
        ("api cards", chart_api_cards, have_model and have_data),
    ]:
        if not needed:
            print(f"[SKIP] {name}: trained model / synthetic data not found")
            continue
        try:
            fn()
        except Exception as exc:  # missing artifacts etc. — other charts still ship
            print(f"[SKIP] {name}: {exc}")


if __name__ == "__main__":
    main()
