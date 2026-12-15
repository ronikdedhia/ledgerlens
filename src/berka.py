"""
Berka (PKDD'99 Czech bank) dataset: real transactions and loan outcomes.

The dataset holds 4,500 accounts, ~1.06M transactions (1993–1998) and
682 loans with a repayment status:

    A  finished, paid in full         → good
    B  finished, not paid             → bad
    C  running, payments on schedule  → good
    D  running, client in debt        → bad

Each loan becomes one training example: features are computed only from
the account's transactions *before* the loan date (no look-ahead), and
the label is 1 for status B or D. There is at most one loan per account.

Protected attributes for the fairness audit come from the account
owner's ``birth_number`` (YYMMDD, with 50 added to the month for women):
gender and age at the loan date. They are never model features.

Download:  python -m src.berka download
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BERKA_DIR = PROJECT_ROOT / "data" / "berka"
# Wayback Machine raw snapshot ("id_" = original bytes, no archive wrapper)
# of the PKDD'99 challenge download; the original host is offline.
ZIP_URL = (
    "https://web.archive.org/web/20070214120527id_/"
    "http://lisp.vse.cz/pkdd99/DATA/data_berka.zip"
)
ZIP_SHA256 = "affa4477572e9d8f2de6beff8a525d37c056d5d8e4a9670dd8c7636208c002ce"

BAD_STATUSES = {"B", "D"}

# Czech codes → English bank-statement style descriptions.
_K_SYMBOL_DESC = {
    "POJISTNE": "INSURANCE PAYMENT",
    "SLUZBY": "STATEMENT FEE",
    "UROK": "INTEREST CREDITED",
    "SANKC. UROK": "PENALTY INTEREST NEGATIVE BALANCE",
    "SIPO": "HOUSEHOLD UTILITY PAYMENT",
    "DUCHOD": "PENSION CREDIT",
    "UVER": "LOAN INSTALMENT",
}
_OPERATION_DESC = {
    "VYBER KARTOU": "CARD WITHDRAWAL",
    "VKLAD": "CASH DEPOSIT",
    "PREVOD Z UCTU": "TRANSFER IN FROM OTHER BANK",
    "VYBER": "CASH WITHDRAWAL",
    "PREVOD NA UCET": "TRANSFER OUT TO OTHER BANK",
}


def download(force: bool = False) -> Path:
    """Fetch and unpack the dataset into data/berka/, verifying its SHA-256."""
    BERKA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = BERKA_DIR / "data_berka.zip"
    if force or not zip_path.exists():
        print(f"Downloading {ZIP_URL} …")
        req = urllib.request.Request(ZIP_URL, headers={"User-Agent": "ledgerlens/1.2"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            zip_path.write_bytes(resp.read())
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        zip_path.unlink()
        raise RuntimeError(f"Checksum mismatch for {zip_path} (got {digest}); file removed.")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(BERKA_DIR)
    print(f"[OK] Berka data in {BERKA_DIR}")
    return BERKA_DIR


def available() -> bool:
    return all((BERKA_DIR / f).exists() for f in ("trans.asc", "loan.asc", "disp.asc", "client.asc"))


def _read(name: str, date_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    df = pd.read_csv(BERKA_DIR / name, sep=";", low_memory=False)
    for c in date_cols:
        df[c] = pd.to_datetime(df[c].astype(str), format="%y%m%d").dt.date
    return df


def _describe(row) -> str:
    k = row.k_symbol.strip() if isinstance(row.k_symbol, str) else ""
    if k in _K_SYMBOL_DESC:
        return _K_SYMBOL_DESC[k]
    if isinstance(row.operation, str) and row.operation in _OPERATION_DESC:
        return _OPERATION_DESC[row.operation]
    return "CREDIT" if row.type == "PRIJEM" else "DEBIT"


@lru_cache(maxsize=1)
def load_loans() -> pd.DataFrame:
    """One row per loan with label, owner gender and age band."""
    loans = _read("loan.asc", ("date",))
    disp = _read("disp.asc")
    client = _read("client.asc")

    owners = disp[disp["type"] == "OWNER"][["account_id", "client_id"]]
    bn = client["birth_number"].astype(int)
    month = (bn // 100) % 100
    client["gender"] = (month > 50).map({True: "female", False: "male"})
    yy, mm, dd = bn // 10000, month.where(month <= 50, month - 50), bn % 100
    client["birth_date"] = pd.to_datetime(
        dict(year=1900 + yy, month=mm, day=dd), errors="coerce"
    ).dt.date

    df = loans.merge(owners, on="account_id").merge(
        client[["client_id", "gender", "birth_date"]], on="client_id"
    )
    age = df.apply(lambda r: (r["date"] - r["birth_date"]).days / 365.25, axis=1)
    df["age_band"] = pd.cut(age, [0, 30, 45, 200], labels=["<30", "30-45", "45+"]).astype(str)
    df["label"] = df["status"].isin(BAD_STATUSES).astype(int)
    return df.sort_values("date").reset_index(drop=True)


@lru_cache(maxsize=1)
def _transactions() -> pd.DataFrame:
    t = _read("trans.asc", ("date",))
    loan_accounts = set(load_loans()["account_id"])
    t = t[t["account_id"].isin(loan_accounts)].copy()
    sign = t["type"].map({"PRIJEM": 1.0, "VYDAJ": -1.0, "VYBER": -1.0})
    t["signed_amount"] = t["amount"] * sign
    t["description"] = [_describe(r) for r in t.itertuples(index=False)]
    return t.sort_values(["account_id", "date", "trans_id"])


def pre_loan_transactions(account_id: int) -> list[dict]:
    """Transactions strictly before the account's loan date, in API format."""
    loan = load_loans().set_index("account_id").loc[account_id]
    t = _transactions()
    rows = t[(t["account_id"] == account_id) & (t["date"] < loan["date"])]
    return [
        {
            "transaction_id": str(r.trans_id),
            "account_id": f"berka_{account_id}",
            "raw_date": r.date.isoformat(),
            "description": r.description,
            "amount": float(r.signed_amount),
            "direction": "credit" if r.signed_amount > 0 else "debit",
            "mcc": None,
            "balance_after": float(r.balance),
        }
        for r in rows.itertuples(index=False)
        if r.signed_amount != 0
    ]


def application(account_id: int) -> dict:
    """The real loan application for an account, as an /underwrite request."""
    loan = load_loans().set_index("account_id").loc[account_id]
    return {
        "borrower_id": f"berka_loan_{loan['loan_id']}",
        "account_id": f"berka_{account_id}",
        "loan_amount_requested": float(loan["amount"]),
        "loan_term_months": int(loan["duration"]),
        # Decide on the day before the loan was granted.
        "application_date": (loan["date"] - timedelta(days=1)).isoformat(),
        "transactions": pre_loan_transactions(account_id),
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "download":
        download(force="--force" in sys.argv)
    else:
        print("usage: python -m src.berka download [--force]")
