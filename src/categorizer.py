"""
NLP transaction narrator classifier.

Trains a TF-IDF + Logistic Regression model on messy bank-statement
strings to map merchant descriptors to normalized categories.

Design principles
-----------------
- Raw bank strings are notoriously messy: inconsistent casing, abbreviations,
  embedded store numbers, truncated text from field-width limits.
- The classifier must be robust to these variations. We normalize
  descriptions by upper-casing, stripping punctuation, removing
  common bank-processor prefixes, and extracting TF-IDF word n-gram
  features (1-2 grams).

The model is trained from keyword seed descriptors (see
``TransactionCategorizer.load_or_train``) and persisted next to the
project's ``models/`` directory for the API to load at startup. If no
trained model is available, MCC lookup and keyword heuristics still
apply.
"""

from __future__ import annotations

import re
import pickle
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .schemas import TransactionCategory, TransactionNormalized, Direction, TransactionStatus


# ---------------------------------------------------------------------------
# Description normalization
# ---------------------------------------------------------------------------
BANK_PREFIXES = [
    "POS ", "PURCHASE ", "DEBIT ", "ATM ", "ACH ", "CARD ", "EFT ",
    "TRANSFER ", "PAYMENT ", "BILL PAY ", " ONLINE ", " CASH ",
]

def normalize_description(raw: str) -> str:
    """
    Normalize a raw bank descriptor for classification.

    Steps:
      1. Upper-case.
      2. Strip common bank-processor prefixes.
      3. Remove store numbers, alphanumeric noise.
      4. Collapse whitespace.
    """
    text = raw.upper().strip()
    for prefix in BANK_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    # Remove punctuation except spaces and dots already handled
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    # Remove standalone numbers (store IDs, terminal codes)
    text = re.sub(r"\b\d+[A-Z]?\b", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Rule-based MCC heuristics (fallback when TF-IDF model unavailable)
# ---------------------------------------------------------------------------
# Real ISO 18245 merchant category codes. MCCs describe the *merchant* on
# card debits; incoming credits (payroll, UPI/NEFT receipts) carry no MCC,
# so income is identified from the descriptor instead.
MCC_TO_CATEGORY: dict[int, TransactionCategory] = {
    # Groceries
    5411: TransactionCategory.GROCERIES,   # Grocery stores, supermarkets
    5499: TransactionCategory.GROCERIES,   # Misc food stores
    # Dining
    5812: TransactionCategory.DINING,      # Eating places, restaurants
    5813: TransactionCategory.DINING,      # Bars, taverns, nightclubs
    5814: TransactionCategory.DINING,      # Fast food
    # Utilities
    4900: TransactionCategory.UTILITIES,   # Electric, gas, water, sanitary
    4814: TransactionCategory.UTILITIES,   # Telecom services
    # Transport
    4111: TransactionCategory.TRANSPORT,   # Local/suburban commuter transport
    4121: TransactionCategory.TRANSPORT,   # Taxicabs, limousines
    4131: TransactionCategory.TRANSPORT,   # Bus lines
    5541: TransactionCategory.TRANSPORT,   # Service stations
    5542: TransactionCategory.TRANSPORT,   # Automated fuel dispensers
    7523: TransactionCategory.TRANSPORT,   # Parking lots, garages
    # Health
    5912: TransactionCategory.HEALTH,      # Drug stores, pharmacies
    8011: TransactionCategory.HEALTH,      # Doctors
    8021: TransactionCategory.HEALTH,      # Dentists, orthodontists
    8062: TransactionCategory.HEALTH,      # Hospitals
    # Shopping
    5311: TransactionCategory.SHOPPING,    # Department stores
    5651: TransactionCategory.SHOPPING,    # Family clothing stores
    5941: TransactionCategory.SHOPPING,    # Sporting goods stores
    5999: TransactionCategory.SHOPPING,    # Misc retail
    # Rent (usually a bank transfer with no MCC; 6513 when paid by card)
    6513: TransactionCategory.RENT,        # Real estate agents/managers, rentals
    # Entertainment
    7832: TransactionCategory.ENTERTAINMENT,  # Motion picture theaters
    7997: TransactionCategory.ENTERTAINMENT,  # Membership clubs, gyms
    # Gambling
    7995: TransactionCategory.GAMBLING,    # Betting, casino chips, lottery
    7800: TransactionCategory.GAMBLING,    # Government-owned lotteries
    7801: TransactionCategory.GAMBLING,    # Government-licensed online casinos
    7802: TransactionCategory.GAMBLING,    # Government-licensed horse/dog racing
    9406: TransactionCategory.GAMBLING,    # Government-owned lotteries (non-US)
    # Quasi-cash (money orders, wallet top-ups) — a liquidity-stress signal.
    # ATM withdrawals (6011) are deliberately NOT mapped here: taking out
    # your own deposit is not a cash advance.
    6051: TransactionCategory.CASH_ADVANCE,
}

RISK_MCC_SET = {7995, 7800, 7801, 7802, 9406, 6051}

KEYWORD_MAP = {
    TransactionCategory.GAMBLING: ["CASINO", "GAMBLING", "BETTING", "GAMING", "LOTTERY", "SLOT"],
    TransactionCategory.GROCERIES: ["GROCERY", "SUPERMARKET", "FOOD MART", "GROCERIES"],
    TransactionCategory.DINING: ["RESTAURANT", "DINER", "EATERY", "TAVERN", "BAR", "GRILL"],
    TransactionCategory.UTILITIES: ["ELECTRIC", "POWER UTILITY", "GAS COMPANY", "WATER DEPT"],
    TransactionCategory.TRANSPORT: ["GAS STATION", "PARKING", "METRO", "TRANSIT", "SHELL", "EXXON"],
    TransactionCategory.HEALTH: ["DR.", "MD", "CLINIC", "DENTAL", "HEALTH CENTER", "DOCTOR"],
    TransactionCategory.SHOPPING: ["CLOTHING", "SPORTS AUTHORITY", "DEPARTMENT STORE", "MALL"],
    TransactionCategory.RENT: ["RENT", "HOUSING PAYMENT", "APARTMENT"],
    TransactionCategory.ENTERTAINMENT: ["CINEMA", "MOVIE", "CLUB", "THEATER"],
    TransactionCategory.CASH_ADVANCE: ["PAYDAY", "CASH ADVANCE", "CASH ADV"],
    TransactionCategory.SALARY: ["PAYROLL", "SALARY", "WAGES", "EMPLOYER"],
    TransactionCategory.INCOME: ["DIRECT DEPOSIT", "TRANSFER IN", "ACH CREDIT", "NEFT CR", "UPI CR", "IMPS CR"],
    # Moving your own money is neutral. Listed explicitly so "CASH" in a
    # withdrawal is never read as a cash advance.
    TransactionCategory.OTHER: ["ATM WITHDRAWAL", "CASH WITHDRAWAL", "CARD WITHDRAWAL", "CASH DEPOSIT"],
}

# The TF-IDF model is trained on a few seed phrases, so on unfamiliar text
# it spreads probability almost evenly. Below this confidence its guess is
# noise and the transaction is left as OTHER.
ML_MIN_CONFIDENCE = 0.50


# ---------------------------------------------------------------------------
# Classifier (TF-IDF + Logistic Regression)
# ---------------------------------------------------------------------------
@dataclass
class CategorizerConfig:
    vocabulary: dict[str, str]  # text-token → category mapping for seeding
    # Anchored to the project root (not the process CWD) so launching the
    # API from any directory loads/saves the same categorizer. ``None``
    # resolves to ``<project_root>/models/categorizer.pkl``.
    model_path: Optional[Path] = None
    ngram_range: tuple[int, int] = (1, 2)
    max_features: int = 5000

    def resolved_model_path(self) -> Path:
        if self.model_path is not None:
            return self.model_path
        return Path(__file__).resolve().parent.parent / "models" / "categorizer.pkl"


class TransactionCategorizer:
    """
    TF-IDF + Logistic Regression narrator classifier.

    Usage
    -----
    >>> cat = TransactionCategorizer()
    >>> cat.load_or_train()
    >>> result = cat.categorize("POS PURCHASE SHELL GAS #482")
    """

    def __init__(self, config: Optional[CategorizerConfig] = None):
        self.config = config or CategorizerConfig(vocabulary={})
        self.pipeline: Optional[Pipeline] = None
        self._trained = False

    # ── training ───────────────────────────────────────────────────────────
    def load_or_train(self) -> None:
        """
        Load a pre-trained categorizer if available; otherwise train one
        from seed descriptors in the config vocabulary.
        """
        model_path = self.config.resolved_model_path()
        if model_path.exists():
            try:
                with open(model_path, "rb") as f:
                    self.pipeline = pickle.load(f)
                self._trained = True
                return
            except Exception:
                pass

        # Train from scratch using vocabulary entries
        if not self.config.vocabulary:
            # Build a minimal seed set from KEYWORD_MAP
            vocab = {}
            for cat_str, keywords in KEYWORD_MAP.items():
                for kw in keywords:
                    vocab[normalize_description(kw)] = cat_str
            self.config.vocabulary = vocab

        X, y = [], []
        for text, label in self.config.vocabulary.items():
            X.append(text)
            # Store plain string values: numpy mangles str-Enum labels
            y.append(label.value if isinstance(label, TransactionCategory) else str(label))

        if len(set(y)) < 2:
            raise ValueError("Need at least two distinct categories to train")

        vectorizer = TfidfVectorizer(ngram_range=self.config.ngram_range, max_features=self.config.max_features)
        clf = LogisticRegression(max_iter=1000, C=10.0, solver="lbfgs")
        pipe = Pipeline([("tfidf", vectorizer), ("clf", clf)])
        pipe.fit(X, y)
        self.pipeline = pipe
        self._trained = True

        # Persist best-effort: a read-only filesystem must not crash
        # startup when we already hold a trained in-memory pipeline.
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            with open(model_path, "wb") as f:
                pickle.dump(pipe, f)
        except OSError:
            pass

    # ── inference ──────────────────────────────────────────────────────────
    def categorize(self, raw_description: str, mcc: Optional[int] = None) -> TransactionCategory:
        """
        Classify a single bank descriptor into a normalized category.

        Priority:
          1. If MCC is present and maps to a known category, use it.
          2. Keyword heuristic fallback (fast, explainable).
          3. TF-IDF model prediction.
        """
        # 1. MCC lookup
        if mcc is not None and mcc in MCC_TO_CATEGORY:
            return MCC_TO_CATEGORY[mcc]

        normalized = normalize_description(raw_description)

        # 2. Keyword match on word boundaries (highest priority for
        # gambling risk detection). Boundaries prevent false positives
        # like "BAR" inside "BARBER" or "RENT" inside "CURRENT".
        for cat, keywords in KEYWORD_MAP.items():
            if any(re.search(r"\b" + re.escape(kw) + r"\b", normalized) for kw in keywords):
                return cat

        # 3. ML model
        if self.pipeline is not None:
            proba = self.pipeline.predict_proba([normalized])[0]
            best = int(proba.argmax())
            if proba[best] < ML_MIN_CONFIDENCE:
                return TransactionCategory.OTHER
            try:
                return TransactionCategory(self.pipeline.classes_[best])
            except ValueError:
                return TransactionCategory.OTHER

        return TransactionCategory.OTHER

    def categorize_batch(self, transactions: list[TransactionNormalized]) -> list[TransactionNormalized]:
        """Batch-categorize pre-normalized transactions."""
        for txn in transactions:
            txn.category = self.categorize(
                txn.description, None if txn.amount > 0 else txn.mcc
            )
            txn.clean_description = normalize_description(txn.description)
            txn.is_risk_mcc = txn.mcc in RISK_MCC_SET if txn.mcc else False
            if txn.category == TransactionCategory.GAMBLING:
                txn.is_risk_mcc = True
        return transactions


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def parse_transaction_date(raw_date: str) -> datetime.date:
    """
    Parse a messily-formatted bank date string.

    Slash dates are tried DD/MM before MM/DD: ``05/06/2026`` is read
    day-first (the INR/AA convention, and this engine's default), while
    ``06/15/2026`` can only be MM/DD and falls through correctly.
    Raises ValueError if no format matches.
    """
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(raw_date, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: {raw_date}")


def normalize_transactions(
    raw_transactions: list[dict],
    categorizer: TransactionCategorizer,
) -> list[TransactionNormalized]:
    """
    Convert raw aggregator dicts (or Transaction objects) into
    normalized records with parsed dates and categorized descriptions.
    """
    normalized = []
    for raw in raw_transactions:
        if isinstance(raw, dict):
            txn = raw
        else:
            # Pydantic model — use .model_dump()
            txn = raw.model_dump()

        tx_date = txn.get("transaction_date") or parse_transaction_date(txn["raw_date"])
        clean = normalize_description(txn["description"])
        mcc = txn.get("mcc")

        # Determine category. MCCs describe card merchants, so they are
        # only trusted on debits; a credit is categorised by descriptor.
        is_credit = float(txn["amount"]) > 0
        category = categorizer.categorize(txn["description"], None if is_credit else mcc)
        is_risk = (mcc in RISK_MCC_SET) if mcc else False
        if category == TransactionCategory.GAMBLING:
            is_risk = True

        normalized.append(
            TransactionNormalized(
                transaction_id=txn["transaction_id"],
                account_id=txn["account_id"],
                transaction_date=tx_date,
                description=txn["description"],
                clean_description=clean,
                amount=float(txn["amount"]),
                direction=Direction(txn["direction"]),
                status=TransactionStatus(txn.get("status", "posted")),
                category=category,
                mcc=mcc,
                balance_after=txn.get("balance_after"),
                currency=txn.get("currency", "INR"),
                is_risk_mcc=is_risk,
            )
        )

    # Sort oldest-first (aggregators may return in any order)
    normalized.sort(key=lambda t: t.transaction_date)
    return normalized