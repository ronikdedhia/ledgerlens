#!/usr/bin/env python3
"""
Generate 6 months of realistic bank transaction logs across 4 borrower personas.

Personas:
  1. Stable Salaried (steady income, regular expenses, low risk)
  2. Irregular Freelancer (variable income, sporadic expenses, moderate risk)
  3. Over-indebted (high expenses relative to income, missed payments, high risk)
  4. Gambling-risk (discretionary spending patterns with gambling merchant categories, high risk)
"""

import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).parent.parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "synthetic_transactions.json"

# ── Merchant category codes (real ISO 18245 MCCs) ─────────────────────────
# Credits (salary, client payments) carry no MCC in real bank feeds; the
# categorizer identifies them from the descriptor. They are generated with
# mcc=None below.
EXPENSE_MCCs = {
    "groceries": [5411, 5499],          # Grocery stores, misc food stores
    "dining": [5812, 5813, 5814],        # Restaurants, bars, fast food
    "utilities": [4900, 4814],           # Utilities, telecom
    "transport": [5541, 4111, 4121, 7523],  # Fuel, commuter transit, taxi, parking
    "health": [5912, 8011, 8021],        # Pharmacy, doctors, dentists
    "shopping": [5311, 5651, 5941, 5999],  # Dept store, clothing, sporting goods, misc
    "rent": [6513],                      # Real-estate rentals
    "entertainment": [7832, 7997],       # Cinemas, membership clubs/gyms
    "gambling": [7995, 7801, 7802],      # Betting/casino, online casino, racing
    "cash_advance": [6051],              # Quasi-cash (payday / wallet top-ups)
}
RISK_MCCs = {
    "gambling": [7995, 7801, 7802],
    "cash_advance": [6051],
}

# ── Borrower personas ───────────────────────────────────────────────────────
PERSONAS = {
    "stable_salaried": {
        "monthly_net_income": (2500, 8000),
        "transaction_density": 3.5,           # avg txns per day
        "spend_frac": 0.70,
    },
    "irregular_freelancer": {
        "monthly_net_income": (1500, 6000),
        "transaction_density": 2.0,
        "spend_frac": 0.95,
    },
    "over_indebted": {
        "monthly_net_income": (1200, 3500),
        "transaction_density": 5.0,
        "spend_frac": 1.35,
    },
    "gambling_risk": {
        "monthly_net_income": (1800, 5000),
        "transaction_density": 4.0,
        "spend_frac": 1.05,
    },
}


def _generate_monthly_transactions(
    persona_key: str,
    month_offset: int,  # 0 = Jul 2026 (oldest), 5 = Dec 2026 (most recent)
    rng: random.Random,
    borrower_id: str = "",
    account_id: str = "",
) -> list[dict]:
    """
    Generate a realistic mix of transactions for one month for one persona.
    Returns a list of transaction dicts sorted oldest-first within the month.
    """
    persona = PERSONAS[persona_key]
    net_monthly = rng.uniform(*persona["monthly_net_income"])
    # Distribute monthly net into daily amounts
    _m = 7 + month_offset
    _next = datetime(2027, 1, 1) if _m == 12 else datetime(2026, _m + 1, 1)
    days_in_month = (_next - datetime(2026, _m, 1)).days

    # Monthly expense count: realistic account activity (~30-75 debits/mo)
    total_txns = max(30, min(75, int(persona["transaction_density"] * days_in_month * rng.uniform(0.7, 1.1))))

    transactions = []

    # Income events: salaried personas get 2 regular payroll credits/month
    # (~net/2 each); freelancers get 3-7 irregular credits summing to ~net.
    if persona_key == "irregular_freelancer":
        n_income = rng.randint(3, 7)
        income_amounts = [round(net_monthly * rng.uniform(0.08, 0.40), 2) for _ in range(n_income)]
        income_descs = ["NEFT CR CLIENT PAYMENT", "UPI CR FREELANCE", "IMPS CR INVOICE"]
    else:
        n_income = 2
        income_amounts = [round((net_monthly / 2) * rng.uniform(0.9, 1.1), 2) for _ in range(n_income)]
        income_descs = ["PAYROLL ACME CORP", "SALARY PAYMENT EMPLOYER", "DIRECT DEPOSIT PAYROLL"]
    # Salaried borrowers keep one employer descriptor all month.
    salary_desc = rng.choice(income_descs)
    for amt in income_amounts:
        iday = rng.randrange(days_in_month)
        idate = datetime(2026, 7 + month_offset, iday + 1)
        mcc = None
        desc = rng.choice(income_descs) if persona_key == "irregular_freelancer" else salary_desc
        transactions.append(
            {
                "id": f"{persona_key}_{idate.strftime('%Y%m%d')}_{rng.randint(1000, 9999)}",
                "date": idate.strftime("%Y-%m-%d"),
                "date_raw": idate.strftime("%d/%m/%Y"),
                "description": desc,
                "mcc": mcc,
                "amount": amt,
                "balance_after": None,
                "persona": persona_key,
                "borrower_id": borrower_id,
                "account_id": account_id,
                "is_risk_mcc": False,
            }
        )

    day_offsets = [rng.randrange(days_in_month) for _ in range(total_txns)]

    for _ in range(total_txns):
        day = rng.choice(day_offsets)
        day_offsets.remove(day)
        date = datetime(2026, 7 + month_offset, day + 1)

        # All loop transactions are expenses; income events were added above.
        # Expense — pick category weighted by persona
        categories = [k for k in EXPENSE_MCCs if k not in ("gambling", "cash_advance")]
        # Weight toward risk-relevant categories for certain personas
        if persona_key == "gambling_risk" and rng.random() < 0.25:
            cat = "gambling"
        elif persona_key == "over_indebted" and rng.random() < 0.06:
            cat = "cash_advance"
        else:
            cat = rng.choice(categories)
        mccs = EXPENSE_MCCs[cat]
        mcc = rng.choice(mccs)

        # Determine amount based on category and persona
        if cat == "rent":
            amount = round(rng.uniform(800, 1800), 2)
        elif cat == "utilities":
            amount = round(rng.uniform(80, 200), 2)
        elif cat == "groceries":
            amount = round(rng.uniform(60, 300), 2)
        elif cat == "dining":
            amount = round(rng.uniform(30, 150), 2)
        elif cat == "transport":
            amount = round(rng.uniform(15, 80), 2)
        elif cat == "health":
            amount = round(rng.uniform(50, 400), 2)
        elif cat == "shopping":
            amount = round(rng.uniform(40, 250), 2)
        else:
            amount = round(rng.uniform(20, 100), 2)
        sign = -1  # Expenses are negative (debits)

        # Add gambling risk MCC flag
        is_risk = any(mcc == rm for rm in RISK_MCCs["gambling"]) or any(
            mcc == rc for rc in RISK_MCCs["cash_advance"]
        )

        # Description string (what you'd see on a bank statement)
        desc = _transaction_description(mcc, cat, rng)

        transactions.append(
            {
                "id": f"{persona_key}_{date.strftime('%Y%m%d')}_{rng.randint(1000, 9999)}",
                "date": date.strftime("%Y-%m-%d"),
                "date_raw": date.strftime("%d/%m/%Y"),  # messy bank format
                "description": desc,
                "mcc": mcc,
                "amount": round(sign * amount, 2),
                "balance_after": None,  # filled in later
                "persona": persona_key,
                "borrower_id": borrower_id,
                "account_id": account_id,
                "is_risk_mcc": is_risk,
            }
        )

    # Rescale the month's expenses so total spend = spend_frac * net income.
    # This ties expense_ratio to the persona (stable ~0.7, over-indebted ~1.35)
    # instead of leaving it saturated near the cap for everyone.
    expense_total = -sum(tx["amount"] for tx in transactions if tx["amount"] < 0)
    if expense_total > 0:
        target = net_monthly * persona.get("spend_frac", 0.9) * rng.uniform(0.9, 1.1)
        factor = target / expense_total
        for tx in transactions:
            if tx["amount"] < 0:
                tx["amount"] = round(tx["amount"] * factor, 2)

    # Sort oldest first
    transactions.sort(key=lambda t: t["date"])
    return transactions


def _transaction_description(mcc, cat, rng):
    """Generate a messy, realistic bank-statement description for a given MCC."""
    # Common bank descriptor mappings
    descriptors = {
        5411: ["GROCERY STORE #123", "SUPERMARKET #45", "FOOD MART #7B"],
        5499: ["BIGBASKET ORDER", "FOOD MART #7B"],
        5812: ["RESTAURANT XYZ", "BAR & GRILL #8", "EATERY DINER"],
        5813: ["TAVERN PUB", "NIGHTCLUB ENTRY"],
        5814: ["QUICK BURGER #31", "PIZZA EXPRESS"],
        4900: ["ELECTRIC COMPANY", "POWER UTILITY", "WATER DEPT"],
        4814: ["MOBILE RECHARGE", "BROADBAND BILL"],
        5541: ["SHELL GAS #482", "EXXON STATION", "HP PETROL PUMP"],
        4111: ["METRO CARD", "TRANSIT AUTHORITY"],
        4121: ["UBER TRIP", "CITY TAXI"],
        7523: ["PARKING GARAGE #3"],
        5912: ["APOLLO PHARMACY", "DRUG STORE #9"],
        8011: ["DR. SMITH MD", "COMMUNITY CLINIC"],
        8021: ["DENTAL OFFICE"],
        5311: ["DEPARTMENT STORE"],
        5651: ["CLOTHING SHOP #2", "MALL STORE"],
        5941: ["SPORTS AUTHORITY"],
        5999: ["AMAZON MKTPLACE", "GENERAL STORE"],
        6513: ["APARTMENT RENT", "HOUSING PAYMENT"],
        7832: ["CINEMAplex", "MOVIE THEATER"],
        7997: ["HEALTH & RACQUET CLUB", "GYM MEMBERSHIP"],
        7995: ["CASINO RESORT", "OFF-TRACK BETTING"],
        7801: ["ONLINE CASINO", "BETTING APP"],
        7802: ["RACE COURSE BETTING"],
        6051: ["PAYDAY LOAN FEE", "CASH ADVANCE KIOSK"],
    }
    lst = descriptors.get(mcc, ["TRANSACTION"])
    return rng.choice(lst)


def generate_synthetic_dataset(
    output_path: Path = OUTPUT_FILE, n_borrowers: int = 200
) -> dict:
    """
    Generate the full synthetic dataset.

    Returns a summary dict with persona counts and dataset stats.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_transactions = []
    rng_seeds = {
        "stable_salaried": 42,
        "irregular_freelancer": 123,
        "over_indebted": 456,
        "gambling_risk": 789,
    }

    for persona_key in PERSONAS:
        rng = random.Random(rng_seeds[persona_key])
        n_persona = n_borrowers // len(PERSONAS)
        # Distribute remainder
        if persona_key == "stable_salaried":
            n_persona += n_borrowers - (n_borrowers // len(PERSONAS)) * len(PERSONAS)

        for borrower_idx in range(n_persona):
            borrower_id = f"{persona_key}_{borrower_idx + 1:04d}"
            account_id = f"acc_{persona_key}_{borrower_idx + 1:04d}"
            # 6 months: Jul 2026 (offset 0) to Dec 2026 (offset 5).
            # One running balance per borrower, carried across months.
            running_balance = rng.uniform(500, 5000)
            for mo in range(6):
                txns = _generate_monthly_transactions(
                    persona_key, mo, rng,
                    borrower_id=borrower_id, account_id=account_id,
                )
                # Continue the borrower's running balance_after chain
                for tx in txns:
                    running_balance += tx["amount"]  # amount is signed; adding gives change
                    tx["balance_after"] = round(running_balance, 2)
                all_transactions.extend(txns)

    # Shuffle all together slightly to mix personas per date
    rng.shuffle(all_transactions)

    # Deduplicate by date+description+amount within same persona (simulates duplicate entries)
    seen = set()
    deduped = []
    for tx in all_transactions:
        key = (tx.get("account_id", tx["persona"]), tx["date"], tx["description"], abs(tx["amount"]))
        if key not in seen:
            seen.add(key)
            deduped.append(tx)

    # Write to JSON
    from datetime import timezone as _tz
    data = {"generated_at": datetime.now(_tz.utc).isoformat(), "transactions": deduped}
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    # Compute summary stats
    summary = {
        "total_transactions": len(deduped),
        "borrower_count": len({t["account_id"] for t in deduped}),
        "personas": {},
        "date_range": (
            min(t["date"] for t in deduped),
            max(t["date"] for t in deduped),
        ),
        "mcc_distribution": {},
        "risk_mcc_count": sum(1 for t in deduped if t["is_risk_mcc"]),
    }

    for key in PERSONAS:
        pk = key
        ptx = [t for t in deduped if t["persona"] == pk]
        summary["personas"][pk] = {
            "transactions": len(ptx),
            "borrowers": len({t["account_id"] for t in ptx}),
            "mean_income_txn_amount": round(
                np.mean([t["amount"] for t in ptx if t["amount"] > 0]), 2
            ),
            "mean_expense_txn_amount": round(
                np.mean([-t["amount"] for t in ptx if t["amount"] < 0]), 2
            ),
        }

    # MCC distribution
    mcc_counts = {}
    for t in deduped:
        mcc_counts[t["mcc"]] = mcc_counts.get(t["mcc"], 0) + 1
    summary["mcc_distribution"] = {
        str(k): v for k, v in sorted(mcc_counts.items(), key=lambda x: -x[1])[:30]
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "synthetic_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Generated {summary['total_transactions']} transactions across {summary['borrower_count']} borrowers")
    print(f"   Date range: {summary['date_range'][0]} to {summary['date_range'][1]}")
    print(f"   Risk MCCs: {summary['risk_mcc_count']}")
    return summary


if __name__ == "__main__":
    summary = generate_synthetic_dataset()