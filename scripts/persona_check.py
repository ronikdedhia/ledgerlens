"""Score the first N synthetic borrowers of each persona through the API.

Run:  python -m scripts.persona_check
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.api import app  # noqa: E402

PER_PERSONA = 10


def persona_decisions(per_persona: int = PER_PERSONA, loan: float = 12000) -> dict[str, collections.Counter]:
    """Decision counts for the first ``per_persona`` borrowers of each persona."""
    raw = json.loads((ROOT / "data" / "synthetic_transactions.json").read_text())["transactions"]
    by_account: dict[str, list] = collections.defaultdict(list)
    for t in raw:
        by_account[t["account_id"]].append(t)

    results: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with TestClient(app) as client:
        for acc, txns in by_account.items():
            persona = "_".join(acc.split("_")[1:-1])
            if sum(results[persona].values()) >= per_persona:
                continue
            payload = {
                "borrower_id": acc,
                "account_id": acc,
                "loan_amount_requested": loan,
                "loan_term_months": 12,
                "transactions": [
                    {
                        "transaction_id": f"{t['id']}_{i}",
                        "account_id": acc,
                        "raw_date": t["date_raw"],
                        "description": t["description"],
                        "amount": t["amount"],
                        "direction": "credit" if t["amount"] >= 0 else "debit",
                        "mcc": t["mcc"],
                        "balance_after": t["balance_after"],
                    }
                    for i, t in enumerate(txns)
                ],
            }
            resp = client.post("/underwrite", json=payload)
            resp.raise_for_status()
            results[persona][resp.json()["decision"]] += 1
    return results


def main() -> None:
    for persona, counts in persona_decisions().items():
        print(f"{persona:22s} {dict(counts)}")


if __name__ == "__main__":
    main()
