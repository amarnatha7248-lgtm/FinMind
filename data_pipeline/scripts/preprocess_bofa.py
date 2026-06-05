"""
Converts a raw Bank of America CSV export into the FinMind transaction schema.

Usage:
    python data_pipeline/scripts/preprocess_bofa.py \
        --input  data/raw/bofa_transactions.csv \
        --output data/raw/transactions.csv
"""

import argparse
import csv
import hashlib
import re
from datetime import datetime

# ---------------------------------------------------------------------------
# Category rules — keyword in description → category
# Add/edit these to match your own spending patterns
# ---------------------------------------------------------------------------
CATEGORY_RULES: list[tuple[str, str]] = [
    # Food & Drink
    (r"wholefds|whole foods|trader joe|kroger|safeway|publix|albertsons|aldi|costco|walmart|target food|sprouts", "Groceries"),
    (r"mcdonald|starbucks|chipotle|subway|domino|pizza|doordash|uber eats|grubhub|instacart|chick-fil|taco bell|wendy|burger king|panera|dunkin", "Food & Dining"),
    # Transport
    (r"uber(?! eats)|lyft|metro|transit|parking|exxon|chevron|shell|bp gas|speedway|sunoco|circle k fuel", "Transport"),
    # Streaming & Subscriptions
    (r"netflix|hulu|disney\+|spotify|apple\.com/bill|amazon prime|youtube premium|hbo|paramount|peacock", "Subscriptions"),
    # Shopping
    (r"amazon(?! prime)|walmart(?! food)|best buy|target(?! food)|ebay|etsy|shopify|zara|h&m|nike|adidas", "Shopping"),
    # Utilities & Bills
    (r"at&t|verizon|t-mobile|comcast|xfinity|con ed|pge|duke energy|water bill|utility|insurance|geico|progressive|state farm|allstate", "Bills & Utilities"),
    # Health
    (r"cvs|walgreens|rite aid|pharmacy|clinic|hospital|doctor|dental|vision|health|gym|fitness|planet fitness|anytime fitness", "Health & Fitness"),
    # Travel
    (r"airbnb|hotel|marriott|hilton|hyatt|delta|united|american air|southwest|expedia|booking\.com|vrbo", "Travel"),
    # Income / Transfers
    (r"zelle from|direct deposit|payroll|ach credit|transfer from", "Income"),
    (r"zelle to|venmo|cash app|transfer to|wire transfer", "Transfer"),
    # Entertainment
    (r"ticketmaster|stubhub|amc theatre|cinemark|regal|steam|playstation|xbox|nintendo|spotify", "Entertainment"),
    # Education
    (r"udemy|coursera|chegg|tuition|university|college|student loan", "Education"),
]

PAYMENT_MODE_RULES: list[tuple[str, str]] = [
    (r"zelle", "Zelle"),
    (r"ach debit|ach credit", "ACH"),
    (r"wire transfer", "Wire"),
    (r"venmo|cash app", "P2P"),
    (r"pos debit|debit card|pos purchase", "Debit Card"),
    (r"online transfer", "Online Transfer"),
    (r"atm withdrawal", "ATM"),
    (r"check", "Check"),
]


def categorize(description: str) -> str:
    desc_lower = description.lower()
    for pattern, category in CATEGORY_RULES:
        if re.search(pattern, desc_lower):
            return category
    return "Other"


def detect_payment_mode(description: str) -> str:
    desc_lower = description.lower()
    for pattern, mode in PAYMENT_MODE_RULES:
        if re.search(pattern, desc_lower):
            return mode
    return "Unknown"


def clean_merchant(description: str) -> str:
    """Strip trailing reference numbers, location codes, and noise from BofA descriptions."""
    merchant = re.sub(r"\s+#\w+", "", description)          # remove store numbers like #1234
    merchant = re.sub(r"\s+\d{5,}", "", merchant)           # remove long numeric refs
    merchant = re.sub(r"\*[A-Z0-9]+$", "", merchant)        # remove Amazon-style *AB1CD2
    merchant = re.sub(r"\s{2,}", " ", merchant)             # collapse whitespace
    merchant = re.sub(r"(ACH DEBIT|ACH CREDIT|POS DEBIT|ONLINE TRANSFER|ZELLE)\s+", "", merchant, flags=re.IGNORECASE)
    return merchant.strip().title()


def make_transaction_id(date: str, description: str, amount: str) -> str:
    raw = f"{date}|{description}|{amount}"
    return "txn_" + hashlib.md5(raw.encode()).hexdigest()[:12]


def parse_amount(raw: str) -> tuple[float, str]:
    """Returns (abs_amount, transaction_type)."""
    cleaned = raw.replace(",", "").replace("$", "").strip()
    value = float(cleaned)
    return abs(value), "credit" if value > 0 else "debit"


def reformat_date(raw: str) -> str:
    """Converts MM/DD/YYYY → YYYY-MM-DD HH:MM:SS."""
    dt = datetime.strptime(raw.strip(), "%m/%d/%Y")
    return dt.strftime("%Y-%m-%d 00:00:00")


def preprocess(input_path: str, output_path: str, user_id: str = "user_001") -> None:
    rows_written = 0
    skipped = 0

    fieldnames = [
        "transaction_id", "user_id", "transaction_date", "amount",
        "currency", "merchant", "category", "payment_mode",
        "transaction_type", "description",
    ]

    with open(input_path, newline="", encoding="utf-8-sig") as infile, \
         open(output_path, "w", newline="", encoding="utf-8") as outfile:

        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()

        # BofA CSVs sometimes have header metadata rows before the actual data.
        # We skip lines until we find the real header row that contains "Date".
        reader_lines = infile.readlines()
        data_start = 0
        for i, line in enumerate(reader_lines):
            if line.strip().startswith("Date"):
                data_start = i
                break

        reader = csv.DictReader(reader_lines[data_start:])

        for row in reader:
            raw_date = row.get("Date", "").strip()
            description = row.get("Description", "").strip()
            raw_amount = row.get("Amount", "").strip()

            if not raw_date or not raw_amount or not description:
                skipped += 1
                continue

            try:
                amount, txn_type = parse_amount(raw_amount)
                transaction_date = reformat_date(raw_date)
            except (ValueError, KeyError):
                skipped += 1
                continue

            writer.writerow({
                "transaction_id":   make_transaction_id(raw_date, description, raw_amount),
                "user_id":          user_id,
                "transaction_date": transaction_date,
                "amount":           round(amount, 2),
                "currency":         "USD",
                "merchant":         clean_merchant(description),
                "category":         categorize(description),
                "payment_mode":     detect_payment_mode(description),
                "transaction_type": txn_type,
                "description":      description,
            })
            rows_written += 1

    print(f"Done. {rows_written} transactions written to {output_path}  ({skipped} rows skipped)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True, help="Path to raw BofA CSV")
    parser.add_argument("--output",  required=True, help="Path for cleaned output CSV")
    parser.add_argument("--user_id", default="user_001", help="User identifier to tag rows with")
    args = parser.parse_args()
    preprocess(args.input, args.output, args.user_id)
