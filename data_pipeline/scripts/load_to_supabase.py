"""
Loads the cleaned transactions CSV into Supabase and computes + upserts
the user_features row that P2's agents read.

Usage:
    python data_pipeline/scripts/load_to_supabase.py \
        --input data/raw/transactions.csv \
        --user_id user_001

Requires in .env:
    SUPABASE_URL=https://xxxx.supabase.co
    SUPABASE_KEY=your_service_role_key
"""

import argparse
import os
import sys
from datetime import datetime, timezone
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

CATEGORY_COLUMN_MAP = {
    "Groceries":        "spend_groceries",
    "Food & Dining":    "spend_food_dining",
    "Transport":        "spend_transport",
    "Subscriptions":    "spend_subscriptions",
    "Shopping":         "spend_shopping",
    "Bills & Utilities":"spend_bills",
    "Health & Fitness": "spend_health",
    "Travel":           "spend_travel",
    "Entertainment":    "spend_entertainment",
}


def get_client() -> Client:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        sys.exit("Missing SUPABASE_URL or SUPABASE_KEY in .env")
    return create_client(url, key)


def load_transactions(df: pd.DataFrame, client: Client) -> int:
    """Upsert all transactions — safe to re-run (idempotent)."""
    records = df.to_dict(orient="records")

    # Supabase upsert in batches of 500
    batch_size = 500
    total = 0
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        client.table("transactions").upsert(batch, on_conflict="transaction_id").execute()
        total += len(batch)
        print(f"  Upserted transactions {i+1}–{total}")

    return total


def compute_user_features(df: pd.DataFrame, user_id: str) -> dict:
    """Aggregate the transactions DataFrame into the user_features shape."""
    debits = df[df["transaction_type"] == "debit"].copy()

    # Monthly spend — group by year-month
    debits["month"] = pd.to_datetime(debits["transaction_date"]).dt.to_period("M")
    monthly = debits.groupby("month")["amount"].sum()
    monthly_avg = round(float(monthly.mean()), 2)
    last_month_spend = round(float(monthly.iloc[-1]) if len(monthly) > 0 else 0.0, 2)

    # Credits (income proxy) — sum of all credits excluding transfers
    credits = df[
        (df["transaction_type"] == "credit") &
        (~df["category"].isin(["Transfer", "Payment"]))
    ]["amount"].sum()
    total_debit = debits["amount"].sum()
    savings_rate = round((credits - total_debit) / credits, 4) if credits > 0 else 0.0

    # Category spend
    cat_spend = debits.groupby("category")["amount"].sum().to_dict()
    top_cats = sorted(cat_spend, key=cat_spend.get, reverse=True)[:3]

    # Build the row
    features: dict = {
        "user_id":            user_id,
        "monthly_avg_spend":  monthly_avg,
        "last_month_spend":   last_month_spend,
        "savings_rate":       savings_rate,
        "total_transactions": int(len(debits)),
        "date_from":          str(pd.to_datetime(df["transaction_date"]).min().date()),
        "date_to":            str(pd.to_datetime(df["transaction_date"]).max().date()),
        "top_category_1":     top_cats[0] if len(top_cats) > 0 else None,
        "top_category_2":     top_cats[1] if len(top_cats) > 1 else None,
        "top_category_3":     top_cats[2] if len(top_cats) > 2 else None,
        "updated_at":         datetime.now(timezone.utc).isoformat(),
    }

    # Spend per category
    for cat, col in CATEGORY_COLUMN_MAP.items():
        features[col] = round(float(cat_spend.get(cat, 0.0)), 2)

    # Everything else goes to spend_other
    known = set(CATEGORY_COLUMN_MAP.keys())
    other_spend = sum(v for k, v in cat_spend.items() if k not in known)
    features["spend_other"] = round(float(other_spend), 2)

    return features


def print_features(f: dict) -> None:
    print(f"\n  User features for {f['user_id']}:")
    print(f"    Monthly avg spend : ${f['monthly_avg_spend']:,.2f}")
    print(f"    Last month spend  : ${f['last_month_spend']:,.2f}")
    print(f"    Savings rate      : {f['savings_rate']*100:.1f}%")
    print(f"    Total txns        : {f['total_transactions']}")
    print(f"    Date range        : {f['date_from']} to {f['date_to']}")
    print(f"    Top categories    : {f['top_category_1']}, {f['top_category_2']}, {f['top_category_3']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True, help="Path to transactions.csv")
    parser.add_argument("--user_id", default="user_001")
    args = parser.parse_args()

    print(f"\nConnecting to Supabase...")
    client = get_client()

    print(f"Loading {args.input}...")
    df = pd.read_csv(args.input)
    print(f"  {len(df)} rows loaded")

    print(f"\nUpserting transactions...")
    count = load_transactions(df, client)
    print(f"  Done — {count} rows upserted to 'transactions' table")

    print(f"\nComputing user features...")
    features = compute_user_features(df, args.user_id)
    print_features(features)

    print(f"\nUpserting user_features...")
    client.table("user_features").upsert(features, on_conflict="user_id").execute()
    print(f"  Done — user_features row upserted for {args.user_id}")

    print(f"\nAll done. P2 can now query Supabase for real spending data.\n")


if __name__ == "__main__":
    main()
