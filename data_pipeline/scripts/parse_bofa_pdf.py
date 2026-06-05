"""
Extracts transactions from a Bank of America credit card statement PDF
and writes them to a CSV matching the FinMind transaction schema.

Usage:
    python data_pipeline/scripts/parse_bofa_pdf.py \
        --input  data/raw/bofa_statement.pdf \
        --output data/raw/transactions.csv

Requires:
    pip install pdfplumber
"""

import argparse
import csv
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path

try:
    import pdfplumber
except ImportError:
    sys.exit("pdfplumber not installed. Run: pip install pdfplumber")


# ---------------------------------------------------------------------------
# Regex: matches a transaction line from BofA credit card PDF
# BofA format (two variants):
#   01/15 01/17 AMAZON.COM*AB1CD2EF3 SEATTLE WA  $45.99
#   01/15 01/17 AMAZON.COM*AB1CD2EF3              -$45.99   (credit/return)
# ---------------------------------------------------------------------------
TRANSACTION_PATTERN = re.compile(
    r"^(\d{2}/\d{2})"           # transaction date  MM/DD
    r"\s+(\d{2}/\d{2})"         # posting date      MM/DD
    r"\s+(.+?)"                  # description (non-greedy)
    r"\s+(-?\$?[\d,]+\.\d{2})"  # amount  e.g. $45.99 or -$12.00
    r"\s*$"
)

# Fallback: some PDFs have amount on the same line without posting date
TRANSACTION_PATTERN_ALT = re.compile(
    r"^(\d{2}/\d{2})"
    r"\s+(.+?)"
    r"\s+(-?\$?[\d,]+\.\d{2})"
    r"\s*$"
)

CATEGORY_RULES: list[tuple[str, str]] = [
    (r"wholefds|whole foods|trader joe|kroger|safeway|publix|albertsons|aldi|costco|walmart|sprouts", "Groceries"),
    (r"mcdonald|starbucks|chipotle|subway|domino|pizza|doordash|uber eats|grubhub|instacart|chick-fil|taco bell|wendy|burger king|panera|dunkin", "Food & Dining"),
    (r"uber(?! eats)|lyft|metro|transit|parking|exxon|chevron|shell|bp gas|speedway|sunoco", "Transport"),
    (r"netflix|hulu|disney\+|spotify|apple\.com/bill|amazon prime|youtube|hbo|paramount|peacock", "Subscriptions"),
    (r"amazon(?! prime)|walmart|best buy|target|ebay|etsy|shopify|zara|h&m|nike|adidas", "Shopping"),
    (r"at&t|verizon|t-mobile|comcast|xfinity|utility|insurance|geico|progressive|state farm|allstate", "Bills & Utilities"),
    (r"cvs|walgreens|rite aid|pharmacy|clinic|hospital|doctor|dental|health|gym|fitness|planet fitness", "Health & Fitness"),
    (r"airbnb|hotel|marriott|hilton|hyatt|delta|united|american air|southwest|expedia|booking\.com", "Travel"),
    (r"ticketmaster|stubhub|amc theatre|cinemark|regal|steam|playstation|xbox|nintendo", "Entertainment"),
    (r"payment thank you|autopay|online payment|minimum payment", "Payment"),
]

PAYMENT_MODE_RULES: list[tuple[str, str]] = [
    (r"zelle", "Zelle"),
    (r"venmo|cash app", "P2P"),
    (r"paypal", "PayPal"),
    (r"apple pay", "Apple Pay"),
    (r"google pay", "Google Pay"),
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
    return "Credit Card"  # default for credit card statements


def clean_merchant(description: str) -> str:
    merchant = re.sub(r"\s+#\w+", "", description)
    merchant = re.sub(r"\*[A-Z0-9]+", "", merchant)
    merchant = re.sub(r"\b[A-Z]{2}\s+\d{5}\b", "", merchant)  # strip state+zip
    merchant = re.sub(r"\s{2,}", " ", merchant)
    return merchant.strip().title()


def make_transaction_id(date: str, description: str, amount: str) -> str:
    raw = f"{date}|{description}|{amount}"
    return "txn_" + hashlib.md5(raw.encode()).hexdigest()[:12]


def parse_amount(raw: str) -> tuple[float, str]:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    value = float(cleaned)
    # On credit card statements, positive = charge, negative = credit/return
    return abs(value), "credit" if value < 0 else "debit"


def infer_year(month_day: str, statement_year: int, prev_month: int) -> str:
    """BofA PDFs omit the year. Infer it from statement year + month rollover."""
    month = int(month_day.split("/")[0])
    # If month jumps backward (e.g., Dec → Jan) we're crossing a year boundary
    year = statement_year if month >= prev_month else statement_year + 1
    return f"{year}/{month_day}"


def extract_statement_year(text: str) -> int:
    """Try to find the statement year in the PDF header text."""
    match = re.search(r"Statement Period.*?(\d{4})", text)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(20\d{2})\b", text)
    if match:
        return int(match.group(1))
    return datetime.now().year


def extract_transactions(pdf_path: str) -> list[dict]:
    transactions = []
    statement_year = None

    with pdfplumber.open(pdf_path) as pdf:
        full_text = ""
        for page in pdf.pages:
            full_text += page.extract_text() or ""

        if statement_year is None:
            statement_year = extract_statement_year(full_text)

        prev_month = 1
        in_transactions_section = False

        for line in full_text.splitlines():
            line = line.strip()

            # Detect start of transactions section
            if re.search(r"transactions|activity|purchases", line, re.IGNORECASE):
                in_transactions_section = True
                continue

            # Detect end of transactions section
            if re.search(r"fees charged|interest charged|totals|summary of account", line, re.IGNORECASE):
                in_transactions_section = False
                continue

            if not in_transactions_section:
                continue

            # Try primary pattern first (has posting date)
            match = TRANSACTION_PATTERN.match(line)
            if match:
                txn_date_raw, _, description, amount_raw = match.groups()
            else:
                # Try alt pattern (no posting date column)
                match = TRANSACTION_PATTERN_ALT.match(line)
                if not match:
                    continue
                txn_date_raw, description, amount_raw = match.groups()

            month = int(txn_date_raw.split("/")[0])
            full_date_str = infer_year(txn_date_raw, statement_year, prev_month)
            prev_month = month

            try:
                dt = datetime.strptime(full_date_str, "%Y/%m/%d")
                transaction_date = dt.strftime("%Y-%m-%d 00:00:00")
                amount, txn_type = parse_amount(amount_raw)
            except ValueError:
                continue

            transactions.append({
                "transaction_id":   make_transaction_id(txn_date_raw, description, amount_raw),
                "user_id":          "user_001",
                "transaction_date": transaction_date,
                "amount":           round(amount, 2),
                "currency":         "USD",
                "merchant":         clean_merchant(description),
                "category":         categorize(description),
                "payment_mode":     detect_payment_mode(description),
                "transaction_type": txn_type,
                "description":      description.strip(),
            })

    return transactions


FIELDNAMES = [
    "transaction_id", "user_id", "transaction_date", "amount",
    "currency", "merchant", "category", "payment_mode",
    "transaction_type", "description",
]


def write_csv(transactions: list[dict], output_path: str) -> None:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(transactions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True, help="Path to BofA PDF statement")
    parser.add_argument("--output",  required=True, help="Path for output CSV")
    parser.add_argument("--user_id", default="user_001")
    args = parser.parse_args()

    if not Path(args.input).exists():
        sys.exit(f"File not found: {args.input}")

    print(f"Parsing {args.input} ...")
    transactions = extract_transactions(args.input)

    # Override user_id if provided
    for t in transactions:
        t["user_id"] = args.user_id

    if not transactions:
        print("WARNING: No transactions found. The PDF layout may differ from expected.")
        print("Try Option 1: download as CSV directly from BofA online banking.")
        sys.exit(1)

    write_csv(transactions, args.output)
    print(f"Done. {len(transactions)} transactions written to {args.output}")

    # Print a preview
    print("\nFirst 5 rows:")
    print(f"{'Date':<22} {'Merchant':<30} {'Category':<20} {'Amount':>8} {'Type':<8}")
    print("-" * 90)
    for t in transactions[:5]:
        print(f"{t['transaction_date']:<22} {t['merchant'][:28]:<30} {t['category']:<20} ${t['amount']:>7.2f} {t['transaction_type']}")


if __name__ == "__main__":
    main()
