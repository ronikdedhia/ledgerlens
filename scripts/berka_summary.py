"""Summarise the trained Berka model: feature importance and API decisions.

Run:  python -m scripts.berka_summary
"""

from collections import Counter

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src import berka
from src.api import app

loans = berka.load_loans()
oof = pd.read_csv("models/berka/oof_predictions.csv")

with TestClient(app) as client:
    shap_rows, decisions = [], Counter()
    for row in loans.itertuples():
        body = client.post("/underwrite", json={**berka.application(row.account_id), "model": "berka"}).json()
        decisions[(body["decision"], row.label)] += 1
        shap_rows.append({e["feature"]: e["shap_value"] for e in body["explanations"]})

imp = pd.DataFrame(shap_rows).abs().mean().sort_values(ascending=False)
print("Mean |SHAP| (final model):\n", imp.head(8).round(3).to_string())
print("\nAPI decision x actual label (in-sample, final model):")
for (d, y), n in sorted(decisions.items()):
    print(f"  {d:18s} label={y}: {n}")

for cut in (0.10, 0.15, 0.20):
    approved = oof["oof_pd"] < cut
    print(f"OOF cutoff {cut:.2f}: approve {approved.mean():.1%}, "
          f"default rate approved {oof.loc[approved, 'label'].mean():.1%}, "
          f"declined {oof.loc[~approved, 'label'].mean():.1%}")
print("base default rate", f"{oof['label'].mean():.1%}", "| OOF PD range",
      np.round(oof["oof_pd"].quantile([0, 0.5, 0.95, 1]).to_numpy(), 3))
