"""Tests for the UI's statement upload parser."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from src.schemas import Transaction
from ui.statement import parse_upload

ROOT = Path(__file__).resolve().parent.parent


class _Upload(io.StringIO):
    """Mimics Streamlit's UploadedFile: file-like with a .name."""

    def __init__(self, text: str, name: str):
        super().__init__(text)
        self.name = name


def test_csv_with_optional_columns_missing():
    csv = "Date,Description,Amount\n05/06/2026,PAYROLL ACME,3000\n06/06/2026,GROCERY STORE,-120.5\n"
    account, txns = parse_upload(_Upload(csv, "s.csv"))
    assert account == "uploaded_account"
    assert [t["direction"] for t in txns] == ["credit", "debit"]
    assert txns[0]["mcc"] is None and txns[0]["balance_after"] is None
    for t in txns:
        Transaction(**t)  # accepted by the API schema


def test_json_request_body_keeps_account_id():
    body = {"account_id": "acc_x", "transactions": [
        {"raw_date": "2026-10-01", "description": "SHELL GAS", "amount": -40, "mcc": 5541},
    ]}
    account, txns = parse_upload(_Upload(json.dumps(body), "s.json"))
    assert account == "acc_x" and txns[0]["account_id"] == "acc_x"
    assert txns[0]["mcc"] == 5541


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        parse_upload(_Upload("when,what\n2026-01-01,x\n", "s.csv"))


def test_bundled_sample_statement_parses():
    path = ROOT / "examples" / "sample_statement.csv"
    _, txns = parse_upload(_Upload(path.read_text(), path.name))
    assert len(txns) > 100
    for t in txns:
        Transaction(**t)
