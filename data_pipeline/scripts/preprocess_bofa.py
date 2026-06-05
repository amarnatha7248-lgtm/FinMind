"""
Converts Bank of America CSV exports (checking or credit card) into the
FinMind transaction schema. Accepts a single file or a folder of files,
merges them, and deduplicates.

Usage — single file:
    python data_pipeline/scripts/preprocess_bofa.py \
        --input  data/raw/bofa_jan.csv \
        --output data/raw/transactions.csv

Usage — folder of files (all CSVs merged):
    python data_pipeline/scripts/preprocess_bofa.py \
        --input  data/raw/ \
        --output data/raw/transactions.csv
"""

import argparse
import csv
import hashlib
import re
import sys
from datetime import datetime
from pathlib import Path


# ---------------------------------------------------------------------------
# Category rules — (regex pattern, category label)
# ---------------------------------------------------------------------------
CATEGORY_RULES: list[tuple[str, str]] = [
    # Payments — credit card payments from checking, ATM payments (credits, not spending)
    (r"online payment from chk|payment from chk|atm payment|payment thank you|autopay|online pmt|minimum payment|payment received|mobile payment", "Payment"),
    # Fines & Fees — before Transport so parking tickets don't get swallowed
    (r"prkng|cameratix|parking ticket|violation|dmv fine|toll violation|late fee|annual fee|foreign transaction fee|returned payment", "Fines & Fees"),
    # Government fees
    (r"rmv |rmv e-services|registry of motor|dmv |dept of motor|court|municipal|city of |county of ", "Government Fees"),
    # Groceries — Indian/ethnic grocers added
    (r"wholefds|whole foods|trader joe|kroger|safeway|publix|albertsons|aldi|costco|sprouts|fresh market|food lion|wegmans|harris teeter|family grocery|grocery(?! delivery)|bazaar|indian grocery|desi grocery|patel brothers|h mart|99 ranch", "Groceries"),
    # Food & Dining — chick fil (no hyphen), biryani, local vine, besteas added
    (r"mcdonald|starbucks|chipotle|subway|domino|pizza|doordash|uber eats|grubhub|instacart|chick.?fil|taco bell|wendy|burger king|panera|dunkin|chilis|applebee|olive garden|red lobster|ihop|denny|waffle house|five guys|besteas|boba|bubble tea|cafe|bakery|biryani|grill(?!e)|local vine|restaurant|dining|sushi|ramen|pho|curry|kebab|diner|bar and grill|sports bar", "Food & Dining"),
    # Transport — fuel/gas stations, MBTA added
    (r"uber(?! eats)|lyft|metro|transit|mbta|mticket|parking(?! ticket)|exxon|chevron|shell|bp gas|speedway|sunoco|circle k|wawa|raceway|marathon oil|delta gas|fuel|fuels|food and fuel|gas station", "Transport"),
    # Subscriptions — LinkedIn, Replit, Claude, OpenAI added
    (r"netflix|hulu|disney\+|spotify|apple\.com/bill|amazon prime|youtube premium|hbo|paramount|peacock|sling|fubo|crunchyroll|adobe|microsoft 365|google one|dropbox|icloud|linkedin|linkedinpre|replit|claude\.ai|anthropic|openai|chatgpt|github copilot|cursor|midjourney", "Subscriptions"),
    # Shopping — Walmart variants, luxury fashion, Michaels, ON Running added
    (r"amazon(?! prime)|wal.?mart|wm supercenter|best buy|target|ebay|etsy|shopify|zara|h&m|nike|adidas|gap|old navy|banana republic|tj maxx|marshalls|ross|macys|nordstrom|kohls|wayfair|chewy|dollar tree|dollar general|family dollar|five below|armani|tommy\.com|tommy hilfiger|calvin.?klein|ralph lauren|gucci|louis vuitton|michaels stores|michael's|thgusa|on inc|on running|off white|asos|shein|fashion nova", "Shopping"),
    # Bills & Utilities
    (r"at&t|verizon|t-mobile|comcast|xfinity|utility|insurance|geico|progressive|state farm|allstate|nationwide|liberty mutual|duke energy|con edison|pg&e|electric|water bill|gas bill|rent|mortgage|hoa", "Bills & Utilities"),
    # Health & Fitness
    (r"cvs|walgreens|rite aid|pharmacy|clinic|hospital|doctor|dental|vision|health|gym|fitness|planet fitness|anytime fitness|orange theory|la fitness|ymca|therapy|urgent care", "Health & Fitness"),
    # Travel
    (r"airbnb|hotel|marriott|hilton|hyatt|ihg|wyndham|delta air|united air|american air|southwest|spirit air|frontier|expedia|booking\.com|vrbo|kayak|priceline|car rental|hertz|enterprise|avis", "Travel"),
    # Entertainment
    (r"ticketmaster|stubhub|amc theatre|cinemark|regal|steam|playstation|xbox|nintendo|twitch|eventbrite|live nation", "Entertainment"),
    # Education
    (r"udemy|coursera|chegg|tuition|university|college|student loan|skillshare|pluralsight", "Education"),
    # Services — FedEx, UPS, shipping/printing
    (r"fedex|ups store|usps|staples|office depot|print|shipping|notary", "Services"),
    # Cash
    (r"atm withdrawal|cash advance", "Cash"),
    # Transfers
    (r"zelle|venmo|cash app|paypal|apple cash|google pay", "Transfer"),
]

PAYMENT_MODE_RULES: list[tuple[str, str]] = [
    (r"zelle", "Zelle"),
    (r"venmo", "Venmo"),
    (r"cash app", "Cash App"),
    (r"paypal", "PayPal"),
    (r"apple (pay|cash)", "Apple Pay"),
    (r"google pay", "Google Pay"),
    (r"atm", "ATM"),
]


def categorize(text: str) -> str:
    t = text.lower()
    for pattern, label in CATEGORY_RULES:
        if re.search(pattern, t):
            return label
    return "Other"


def detect_payment_mode(text: str) -> str:
    t = text.lower()
    for pattern, mode in PAYMENT_MODE_RULES:
        if re.search(pattern, t):
            return mode
    return "Credit Card"


def clean_merchant(raw: str) -> str:
    m = re.sub(r"\*[A-Z0-9]+", "", raw)           # AMAZON.COM*AB1CD2 → AMAZON.COM
    m = re.sub(r"#\s*\d+", "", m)                  # store numbers
    m = re.sub(r"\b[A-Z]{2}\s+\d{5}(-\d{4})?\b", "", m)   # state + zip
    m = re.sub(r"\d{3}[-.\s]\d{3}[-.\s]\d{4}", "", m)      # phone numbers
    m = re.sub(r"\s{2,}", " ", m)
    return m.strip().title()


def make_id(date: str, payee: str, amount: str) -> str:
    return "txn_" + hashlib.md5(f"{date}|{payee}|{amount}".encode()).hexdigest()[:12]


def parse_amount(raw: str) -> tuple[float, str]:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    value = float(cleaned)
    # BofA credit card: negative = charge (debit), positive = credit/payment
    return abs(value), "credit" if value > 0 else "debit"


def parse_date(raw: str) -> str:
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return datetime.strptime(raw.strip(), fmt).strftime("%Y-%m-%d 00:00:00")
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date format: {raw!r}")


# ---------------------------------------------------------------------------
# Format detection + row parsing
# ---------------------------------------------------------------------------

def detect_format(headers: list[str]) -> str:
    """
    Returns 'credit_card' or 'checking' based on column names.
    BofA credit card CSV:  Posted Date, Reference Number, Payee, Address, Amount
    BofA checking CSV:     Date, Description, Amount, Running Bal.
    """
    joined = ",".join(h.lower().strip() for h in headers)
    if "payee" in joined or "reference number" in joined:
        return "credit_card"
    return "checking"


def parse_credit_card_row(row: dict, user_id: str) -> dict | None:
    """Parse a BofA credit card CSV row."""
    date_raw   = row.get("Posted Date", "").strip()
    payee      = row.get("Payee", "").strip()
    amount_raw = row.get("Amount", "").strip()

    if not date_raw or not payee or not amount_raw:
        return None

    try:
        transaction_date      = parse_date(date_raw)
        amount, txn_type      = parse_amount(amount_raw)
    except ValueError:
        return None

    return {
        "transaction_id":   make_id(date_raw, payee, amount_raw),
        "user_id":          user_id,
        "transaction_date": transaction_date,
        "amount":           round(amount, 2),
        "currency":         "USD",
        "merchant":         clean_merchant(payee),
        "category":         categorize(payee),
        "payment_mode":     detect_payment_mode(payee),
        "transaction_type": txn_type,
        "description":      payee,
    }


def parse_checking_row(row: dict, user_id: str) -> dict | None:
    """Parse a BofA checking account CSV row."""
    date_raw    = row.get("Date", "").strip()
    description = row.get("Description", "").strip()
    amount_raw  = row.get("Amount", "").strip()

    if not date_raw or not description or not amount_raw:
        return None

    try:
        transaction_date      = parse_date(date_raw)
        amount, txn_type      = parse_amount(amount_raw)
    except ValueError:
        return None

    return {
        "transaction_id":   make_id(date_raw, description, amount_raw),
        "user_id":          user_id,
        "transaction_date": transaction_date,
        "amount":           round(amount, 2),
        "currency":         "USD",
        "merchant":         clean_merchant(description),
        "category":         categorize(description),
        "payment_mode":     detect_payment_mode(description),
        "transaction_type": txn_type,
        "description":      description,
    }


def process_file(path: Path, user_id: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = f.readlines()

    # Skip BofA metadata/summary lines at the top until we hit the real header
    data_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip().lower()
        if stripped.startswith("posted date") or stripped.startswith("date,"):
            data_start = i
            break

    reader = csv.DictReader(lines[data_start:])
    headers = reader.fieldnames or []
    fmt = detect_format(headers)
    parser = parse_credit_card_row if fmt == "credit_card" else parse_checking_row

    skipped = 0
    for row in reader:
        parsed = parser(row, user_id)
        if parsed:
            rows.append(parsed)
        else:
            skipped += 1

    print(f"  {path.name:<40} {fmt:<14} {len(rows):>4} transactions  ({skipped} skipped)")
    return rows


FIELDNAMES = [
    "transaction_id", "user_id", "transaction_date", "amount",
    "currency", "merchant", "category", "payment_mode",
    "transaction_type", "description",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True, help="CSV file or folder containing CSV files")
    parser.add_argument("--output",  required=True, help="Output CSV path")
    parser.add_argument("--user_id", default="user_001", help="User identifier")
    args = parser.parse_args()

    input_path = Path(args.input)

    # Collect all CSV files to process
    if input_path.is_dir():
        files = sorted(input_path.glob("*.csv"))
        if not files:
            sys.exit(f"No CSV files found in {input_path}")
    elif input_path.is_file():
        files = [input_path]
    else:
        sys.exit(f"Path not found: {input_path}")

    print(f"\nProcessing {len(files)} file(s)...\n")

    all_rows: list[dict] = []
    for f in files:
        all_rows.extend(process_file(f, args.user_id))

    # Deduplicate by transaction_id (same txn may appear in overlapping statements)
    seen: set[str] = set()
    unique_rows: list[dict] = []
    dupes = 0
    for row in all_rows:
        if row["transaction_id"] not in seen:
            seen.add(row["transaction_id"])
            unique_rows.append(row)
        else:
            dupes += 1

    # Sort by date ascending
    unique_rows.sort(key=lambda r: r["transaction_date"])

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(unique_rows)

    # Summary
    print(f"\n{'-'*55}")
    print(f"  Total rows collected : {len(all_rows)}")
    print(f"  Duplicates removed   : {dupes}")
    print(f"  Unique transactions  : {len(unique_rows)}")
    print(f"  Output written to    : {output_path}")
    print(f"{'-'*55}\n")

    # Category breakdown
    from collections import Counter
    cat_counts = Counter(r["category"] for r in unique_rows if r["transaction_type"] == "debit")
    print("  Spending by category (debits only):")
    for cat, count in cat_counts.most_common():
        total = sum(r["amount"] for r in unique_rows if r["category"] == cat and r["transaction_type"] == "debit")
        print(f"    {cat:<22} {count:>4} txns   ${total:>9.2f}")

    # Preview first 5
    print(f"\n  First 5 rows:")
    print(f"  {'Date':<12} {'Merchant':<28} {'Category':<20} {'Amount':>8}  {'Type'}")
    print(f"  {'-'*80}")
    for r in unique_rows[:5]:
        date = r["transaction_date"][:10]
        print(f"  {date:<12} {r['merchant'][:26]:<28} {r['category']:<20} ${r['amount']:>7.2f}  {r['transaction_type']}")


if __name__ == "__main__":
    main()
