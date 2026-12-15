"""Parse an uploaded bank statement (CSV or JSON) into API transactions."""

from __future__ import annotations

import json

import pandas as pd


def parse_upload(file) -> tuple[str, list[dict]]:
    """Accept a CSV (date, description, amount[, mcc, balance_after]) or JSON."""
    account_id = "uploaded_account"
    name = file.name.lower()
    if name.endswith(".json"):
        data = json.load(file)
        if isinstance(data, dict) and "transactions" in data:
            account_id = data.get("account_id", account_id)
            data = data["transactions"]
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next((c for c in ("raw_date", "date", "transaction_date") if c in df), None)
    if date_col is None or "description" not in df or "amount" not in df:
        raise ValueError("Need columns: date, description, amount (mcc, balance_after optional).")
    txns = []
    for i, row in df.iterrows():
        amount = float(row["amount"])
        if amount == 0:
            continue
        mcc = row.get("mcc")
        bal = row.get("balance_after")
        txns.append({
            "transaction_id": str(row.get("transaction_id", f"u{i}")),
            "account_id": account_id,
            "raw_date": str(row[date_col])[:10],
            "description": str(row["description"]),
            "amount": amount,
            "direction": "credit" if amount > 0 else "debit",
            "mcc": int(mcc) if pd.notna(mcc) else None,
            "balance_after": float(bal) if pd.notna(bal) else None,
        })
    return account_id, txns
