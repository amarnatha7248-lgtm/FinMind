"""
Tests for the FinMind P1 data pipeline.
Covers: preprocess_bofa.py (categorizer, parser, cleaner) and
        load_to_supabase.py (compute_user_features).
No Spark or Supabase connection required — all tests run offline.
"""

import sys
import os
import pytest
import pandas as pd

# Make scripts importable without installing as a package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data_pipeline.scripts.preprocess_bofa import (
    categorize,
    clean_merchant,
    parse_amount,
    parse_date,
    detect_format,
    make_id,
    process_file,
)
from data_pipeline.scripts.load_to_supabase import compute_user_features


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal transactions DataFrame for feature tests."""
    defaults = {"currency": "USD", "merchant": "Test", "payment_mode": "Credit Card", "description": ""}
    return pd.DataFrame([{**defaults, **r} for r in rows])


# ─────────────────────────────────────────────────────────────────────────────
# TEST 1 — Category rules
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("description,expected", [
    # Subscriptions
    ("NETFLIX.COM 866-579-7172 CA",              "Subscriptions"),
    ("CLAUDE.AI SUBSCRIPTION ANTHROPIC.COM CA",  "Subscriptions"),
    ("OPENAI *CHATGPT SUBSCR OPENAI.COM CA",      "Subscriptions"),
    ("LinkedInPreA *70335106 855-6535653 CA",     "Subscriptions"),
    ("REPLIT, INC. FOSTER CITY CA",               "Subscriptions"),
    ("SPOTIFY USA",                               "Subscriptions"),
    # Transport
    ("UBER HELP.UBER.COM CA",                    "Transport"),
    ("MBTA MTICKET 617-222-3200 MA",             "Transport"),
    ("WELCOME FUELS CANTON GA",                  "Transport"),
    ("A & U FOOD AND FUEL INC FALL RIVER MA",    "Transport"),
    ("LYFT *RIDE",                               "Transport"),
    # Shopping
    ("AMAZON.COM*AB1CD2EF3",                     "Shopping"),
    ("WAL-MART #1181 MARIETTA GA",               "Shopping"),
    ("WM SUPERCENTER #2157 NORTH DARTMO",        "Shopping"),
    ("CALVINKLEIN.COM 866-5130513 NY",           "Shopping"),
    ("Giorgio Armani CorporatioNew York NY",      "Shopping"),
    ("DOLLAR TREE SMYRNA GA",                    "Shopping"),
    ("MICHAELS STORES 2861 TROY MI",             "Shopping"),
    # Food & Dining
    ("DOORDASH MCDONALD'S",                      "Food & Dining"),
    ("BIRYANI N GRILL SMYRNA GA",                "Food & Dining"),
    ("CHICK FIL A 3400212 PEDRICKTOWN NJ",       "Food & Dining"),
    ("BESTEAS- NEW BEDFORD MA",                  "Food & Dining"),
    ("LOCAL VINE ATLANTA GA",                    "Food & Dining"),
    ("STARBUCKS STORE 12345",                    "Food & Dining"),
    # Groceries
    ("WHOLE FOODS MARKET #10",                   "Groceries"),
    ("FAMILY GROCERY NEW BEDFORD MA",            "Groceries"),
    ("BHARATH BAZAAR ATLANTA GA",                "Groceries"),
    ("TRADER JOE'S #123",                        "Groceries"),
    # Payment
    ("Online payment from CHK 1008",             "Payment"),
    ("PAYMENT FROM CHK 1008 CONF#abc123",        "Payment"),
    # Fines & Fees
    ("LATE FEE FOR PAYMENT DUE",                 "Fines & Fees"),
    ("PRKNG&CAMERATIX SERVFEE 212-639-9675 NY",  "Fines & Fees"),
    # Government Fees
    ("RMV E-SERVICES 857-368-8000 MA",           "Government Fees"),
    ("RMV NEW BEDFORD NEW BEDFORD MA",           "Government Fees"),
    # Bills & Utilities
    ("GEICO AUTO INSURANCE",                     "Bills & Utilities"),
    ("COMCAST CABLE",                            "Bills & Utilities"),
    # Health & Fitness
    ("PLANET FITNESS",                           "Health & Fitness"),
    ("CVS PHARMACY #1234",                       "Health & Fitness"),
    # Travel
    ("DELTA AIR LINES",                          "Travel"),
    ("AIRBNB * HM3A2BCDE3",                      "Travel"),
    # Services
    ("FEDEX OFFICE 1554 TMAKS MARIETTA GA",      "Services"),
])
def test_categorize(description, expected):
    assert categorize(description) == expected, (
        f"'{description}' → got '{categorize(description)}', expected '{expected}'"
    )


# ─────────────────────────────────────────────────────────────────────────────
# TEST 2 — Amount parsing
# ─────────────────────────────────────────────────────────────────────────────

def test_parse_amount_negative_is_debit():
    amount, txn_type = parse_amount("-45.99")
    assert amount == 45.99
    assert txn_type == "debit"

def test_parse_amount_positive_is_credit():
    amount, txn_type = parse_amount("500.00")
    assert amount == 500.00
    assert txn_type == "credit"

def test_parse_amount_always_positive():
    amount, _ = parse_amount("-1234.56")
    assert amount > 0

def test_parse_amount_with_commas():
    amount, txn_type = parse_amount("-1,234.56")
    assert amount == 1234.56
    assert txn_type == "debit"

def test_parse_amount_zero_boundary():
    amount, txn_type = parse_amount("0.01")
    assert amount == 0.01
    assert txn_type == "credit"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 3 — Merchant cleaning
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_merchant_strips_reference_code():
    result = clean_merchant("AMAZON.COM*AB1CD2EF3")
    assert "*" not in result

def test_clean_merchant_strips_store_number():
    result = clean_merchant("WAL-MART #1181 MARIETTA GA")
    assert "#1181" not in result

def test_clean_merchant_strips_phone_number():
    result = clean_merchant("RMV E-SERVICES 857-368-8000 MA")
    assert "857-368-8000" not in result

def test_clean_merchant_is_title_case():
    result = clean_merchant("NETFLIX.COM")
    assert result == result.title()

def test_clean_merchant_no_double_spaces():
    result = clean_merchant("FEDEX  OFFICE   1554")
    assert "  " not in result


# ─────────────────────────────────────────────────────────────────────────────
# TEST 4 — Deduplication via transaction ID
# ─────────────────────────────────────────────────────────────────────────────

def test_same_inputs_produce_same_transaction_id():
    id1 = make_id("01/15/2026", "NETFLIX.COM", "-15.49")
    id2 = make_id("01/15/2026", "NETFLIX.COM", "-15.49")
    assert id1 == id2

def test_different_amounts_produce_different_ids():
    id1 = make_id("01/15/2026", "NETFLIX.COM", "-15.49")
    id2 = make_id("01/15/2026", "NETFLIX.COM", "-16.49")
    assert id1 != id2

def test_transaction_id_has_txn_prefix():
    txn_id = make_id("01/15/2026", "NETFLIX.COM", "-15.49")
    assert txn_id.startswith("txn_")

def test_process_file_deduplicates(tmp_path):
    """Two identical rows in the same file → only 1 output row."""
    csv_content = (
        "Posted Date,Reference Number,Payee,Address,Amount\n"
        "01/15/2026,123,NETFLIX.COM,,-15.49\n"
        "01/15/2026,123,NETFLIX.COM,,-15.49\n"
    )
    f = tmp_path / "test.csv"
    f.write_text(csv_content)

    rows = process_file(f, "user_001")
    ids = [r["transaction_id"] for r in rows]
    # Both rows have the same ID — dedup in main() will keep one
    assert len(set(ids)) == 1


# ─────────────────────────────────────────────────────────────────────────────
# TEST 5 — Date parsing
# ─────────────────────────────────────────────────────────────────────────────

def test_parse_date_bofa_format():
    assert parse_date("01/15/2026") == "2026-01-15 00:00:00"

def test_parse_date_iso_format():
    assert parse_date("2026-01-15") == "2026-01-15 00:00:00"

def test_parse_date_end_of_month():
    assert parse_date("02/28/2026") == "2026-02-28 00:00:00"

def test_parse_date_invalid_raises():
    with pytest.raises(ValueError):
        parse_date("not-a-date")


# ─────────────────────────────────────────────────────────────────────────────
# TEST 6 — Format detection
# ─────────────────────────────────────────────────────────────────────────────

def test_detect_format_credit_card():
    headers = ["Posted Date", "Reference Number", "Payee", "Address", "Amount"]
    assert detect_format(headers) == "credit_card"

def test_detect_format_checking():
    headers = ["Date", "Description", "Amount", "Running Bal."]
    assert detect_format(headers) == "checking"

def test_detect_format_case_insensitive():
    headers = ["posted date", "payee", "amount"]
    assert detect_format(headers) == "credit_card"


# ─────────────────────────────────────────────────────────────────────────────
# TEST 7 — compute_user_features: monthly average spend
# ─────────────────────────────────────────────────────────────────────────────

def test_monthly_avg_spend_two_months():
    df = make_df([
        {"transaction_date": "2026-01-10 00:00:00", "amount": 100.0, "transaction_type": "debit",  "category": "Shopping"},
        {"transaction_date": "2026-01-20 00:00:00", "amount": 200.0, "transaction_type": "debit",  "category": "Shopping"},
        {"transaction_date": "2026-02-05 00:00:00", "amount": 150.0, "transaction_type": "debit",  "category": "Transport"},
    ])
    features = compute_user_features(df, "user_001")
    # Jan=$300, Feb=$150 → avg=$225
    assert features["monthly_avg_spend"] == 225.0

def test_last_month_spend_is_most_recent():
    df = make_df([
        {"transaction_date": "2026-01-10 00:00:00", "amount": 300.0, "transaction_type": "debit", "category": "Shopping"},
        {"transaction_date": "2026-02-10 00:00:00", "amount": 150.0, "transaction_type": "debit", "category": "Transport"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["last_month_spend"] == 150.0


# ─────────────────────────────────────────────────────────────────────────────
# TEST 8 — compute_user_features: top categories
# ─────────────────────────────────────────────────────────────────────────────

def test_top_categories_ordered_by_spend():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 800.0, "transaction_type": "debit", "category": "Transport"},
        {"transaction_date": "2026-01-02 00:00:00", "amount": 400.0, "transaction_type": "debit", "category": "Shopping"},
        {"transaction_date": "2026-01-03 00:00:00", "amount": 200.0, "transaction_type": "debit", "category": "Food & Dining"},
        {"transaction_date": "2026-01-04 00:00:00", "amount": 100.0, "transaction_type": "debit", "category": "Groceries"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["top_category_1"] == "Transport"
    assert features["top_category_2"] == "Shopping"
    assert features["top_category_3"] == "Food & Dining"

def test_top_categories_handles_fewer_than_three():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 100.0, "transaction_type": "debit", "category": "Shopping"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["top_category_1"] == "Shopping"
    assert features["top_category_2"] is None
    assert features["top_category_3"] is None


# ─────────────────────────────────────────────────────────────────────────────
# TEST 9 — compute_user_features: credits excluded from spend
# ─────────────────────────────────────────────────────────────────────────────

def test_credits_excluded_from_spend_totals():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 500.0, "transaction_type": "debit",  "category": "Shopping"},
        {"transaction_date": "2026-01-02 00:00:00", "amount": 200.0, "transaction_type": "credit", "category": "Shopping"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["spend_shopping"] == 500.0   # credit not counted

def test_total_transactions_counts_only_debits():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 100.0, "transaction_type": "debit",  "category": "Shopping"},
        {"transaction_date": "2026-01-02 00:00:00", "amount": 700.0, "transaction_type": "credit", "category": "Payment"},
        {"transaction_date": "2026-01-03 00:00:00", "amount": 50.0,  "transaction_type": "debit",  "category": "Groceries"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["total_transactions"] == 2   # 2 debits only


# ─────────────────────────────────────────────────────────────────────────────
# TEST 10 — compute_user_features: category column mapping
# ─────────────────────────────────────────────────────────────────────────────

def test_category_columns_map_correctly():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 50.0,  "transaction_type": "debit", "category": "Transport"},
        {"transaction_date": "2026-01-02 00:00:00", "amount": 30.0,  "transaction_type": "debit", "category": "Groceries"},
        {"transaction_date": "2026-01-03 00:00:00", "amount": 20.0,  "transaction_type": "debit", "category": "Subscriptions"},
        {"transaction_date": "2026-01-04 00:00:00", "amount": 15.0,  "transaction_type": "debit", "category": "Food & Dining"},
        {"transaction_date": "2026-01-05 00:00:00", "amount": 100.0, "transaction_type": "debit", "category": "Shopping"},
        {"transaction_date": "2026-01-06 00:00:00", "amount": 60.0,  "transaction_type": "debit", "category": "Bills & Utilities"},
        {"transaction_date": "2026-01-07 00:00:00", "amount": 40.0,  "transaction_type": "debit", "category": "Health & Fitness"},
        {"transaction_date": "2026-01-08 00:00:00", "amount": 200.0, "transaction_type": "debit", "category": "Travel"},
        {"transaction_date": "2026-01-09 00:00:00", "amount": 25.0,  "transaction_type": "debit", "category": "Entertainment"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["spend_transport"]     == 50.0
    assert features["spend_groceries"]     == 30.0
    assert features["spend_subscriptions"] == 20.0
    assert features["spend_food_dining"]   == 15.0
    assert features["spend_shopping"]      == 100.0
    assert features["spend_bills"]         == 60.0
    assert features["spend_health"]        == 40.0
    assert features["spend_travel"]        == 200.0
    assert features["spend_entertainment"] == 25.0

def test_unknown_categories_go_to_spend_other():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 75.0, "transaction_type": "debit", "category": "Government Fees"},
        {"transaction_date": "2026-01-02 00:00:00", "amount": 25.0, "transaction_type": "debit", "category": "Fines & Fees"},
    ])
    features = compute_user_features(df, "user_001")
    assert features["spend_other"] == 100.0

def test_user_id_in_features():
    df = make_df([
        {"transaction_date": "2026-01-01 00:00:00", "amount": 10.0, "transaction_type": "debit", "category": "Shopping"},
    ])
    features = compute_user_features(df, "user_abc")
    assert features["user_id"] == "user_abc"
