
import pandas as pd
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "subscribers.csv"
OUTPUT_FILE = BASE_DIR / "data" / "clean_subscribers.csv"

RAW_DIR = BASE_DIR / "data"
OUTPUT_DIR = RAW_DIR / "clean"

def clean_subscribers():

    # Load subscribers data
    df = pd.read_csv(INPUT_FILE)

    print("Original records:", len(df))

    # 1. Remove exact duplicate rows
    df = df.drop_duplicates().copy()

    print("Records after removing duplicates:", len(df))

    # 2. Standardise city names
    city_mapping = {
        "bangalore": "Bengaluru",
        "bombay": "Mumbai",
        "madras": "Chennai",
        "calcutta": "Kolkata",
        "new delhi": "Delhi",
        "hyd": "Hyderabad",
        "mumbai": "Mumbai",
        "delhi": "Delhi",
        "chennai": "Chennai",
        "bengaluru": "Bengaluru",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
        "kolkata": "Kolkata"
    }

    df["city"] = (
        df["city"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .map(city_mapping)
    )

    # 3. Standardise auto_renew to Yes / No
    renew_mapping = {
        "yes": "Yes",
        "y": "Yes",
        "true": "Yes",
        "1": "Yes",
        "no": "No",
        "n": "No",
        "false": "No",
        "0": "No"
    }

    df["auto_renew"] = (
        df["auto_renew"]
        .astype("string")
        .str.strip()
        .str.casefold()
        .map(renew_mapping)
    )

    # 4. Convert invalid ages to missing values
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    df.loc[
        ~df["age"].between(10, 100),
        "age"
    ] = pd.NA

    # 5. Save cleaned data
    df.to_csv(OUTPUT_FILE, index=False)

    # 6. Validation against reference counts
    print("\n--- VALIDATION RESULTS ---")

    expected_cities = {
        "Mumbai": 524,
        "Delhi": 436,
        "Chennai": 391,
        "Bengaluru": 386,
        "Hyderabad": 262,
        "Pune": 245,
        "Kolkata": 156
    }

    actual_cities = df["city"].value_counts().to_dict()

    print("\nCity counts:")
    print(df["city"].value_counts())

    assert actual_cities == expected_cities, \
        f"City counts mismatch: {actual_cities}"

    print("\nAuto renew counts:")
    print(df["auto_renew"].value_counts())

    expected_renew = {"No": 1355, "Yes": 1045}
    actual_renew = df["auto_renew"].value_counts().to_dict()

    assert actual_renew == expected_renew, \
        f"Auto renew mismatch: {actual_renew}"

    assert len(df) == 2400, "Expected 2,400 records"

    assert df["age"].isna().sum() == 104, \
        "Expected 104 missing ages"

    assert df["payment_mode"].isna().sum() == 114, \
        "Expected 114 missing payment modes"

    print("\nTotal records:", len(df))
    print("Missing ages:", df["age"].isna().sum())
    print("Missing payment modes:", df["payment_mode"].isna().sum())

    print("\nAll Task 1 validations passed!")
    print("Cleaned file saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    clean_subscribers()


# ============================================================
# TASK 2: CLEAN RECHARGES
# ============================================================

import shutil

# Load subscribers data
df = pd.read_csv(INPUT_FILE)

# Keep a copy of cleaned subscribers for recharge lookup
subscribers = df.copy()

# File paths
RECHARGES_FILE = BASE_DIR / "data" / "recharges.csv"
PLANS_FILE = BASE_DIR / "data" / "plans.csv"

CLEAN_RECHARGES_FILE = OUTPUT_DIR / "recharges.csv"
CLEAN_PLANS_FILE = OUTPUT_DIR / "plans.csv"

# Read raw recharge data
recharges = pd.read_csv(RECHARGES_FILE)

initial_recharge_rows = len(recharges)

# 1. Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()
duplicates_removed = initial_recharge_rows - len(recharges)

# 2. Remove recharges belonging to unknown subscribers
valid_subscriber_ids = set(subscribers["subscriber_id"].dropna())

before_invalid_removal = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

invalid_subscriber_rows_removed = (
    before_invalid_removal - len(recharges)
)

# 3. Convert status to lowercase
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# 4. Convert amount_inr to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"]
    .astype("string")
    .str.replace(",", "", regex=False)
    .str.strip(),
    errors="coerce"
)

# 5. Rebuild invalid amounts using subscriber monthly recharge
# Create a unique subscriber lookup
monthly_recharge_lookup = (
    subscribers[
        ["subscriber_id", "monthly_recharge_inr"]
    ]
    .drop_duplicates(subset=["subscriber_id"])
    .set_index("subscriber_id")["monthly_recharge_inr"]
)

invalid_amounts = recharges["amount_inr"].isna()

amounts_rebuilt = int(invalid_amounts.sum())

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_recharge_lookup)
)

# Ensure rebuilt amounts are numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# 6. Parse recharge_date as date
invalid_dates_before = int(
    pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    ).isna().sum()
)

recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Save cleaned recharges
recharges.to_csv(CLEAN_RECHARGES_FILE, index=False)

# 7. Copy plans unchanged
shutil.copy2(PLANS_FILE, CLEAN_PLANS_FILE)

# ============================================================
# TASK 2: VALIDATION
# ============================================================

status_counts = recharges["status"].value_counts()

successful_amount = recharges.loc[
    recharges["status"] == "success", "amount_inr"
].sum()

print("\n--- RECHARGES CLEANING RESULTS ---")

print("Initial rows:", initial_recharge_rows)
print("Exact duplicates removed:", duplicates_removed)
print("Invalid subscriber rows removed:", invalid_subscriber_rows_removed)
print("Remaining recharge rows:", len(recharges))

print("\nAmounts rebuilt:", amounts_rebuilt)

print("\nStatus counts:")
print(status_counts)

print("\nSuccessful recharge amount: INR", int(successful_amount))

print("\nInvalid dates:", invalid_dates_before)

# ============================================================
# TASK 2: UPDATE README
# ============================================================

readme_file = BASE_DIR / "README.md"

readme_section = f"""
## Data Cleaning – Recharges

The following cleaning rules were applied:

1. Removed exact duplicate recharge rows.
   - Rows removed: {duplicates_removed}

2. Removed recharge rows where subscriber_id does not
   exist in the cleaned subscribers table.
   - Rows removed: {invalid_subscriber_rows_removed}

3. Converted recharge status to lowercase.

4. Converted amount_inr into numeric values.
   - Non-numeric or missing amounts were rebuilt using
     the corresponding subscriber's monthly_recharge_inr.
   - Amounts rebuilt: {amounts_rebuilt}

5. Converted recharge_date into datetime values.
   - Invalid dates after parsing: {invalid_dates_before}

6. Copied plans.csv unchanged into data/clean/.

### Recharge Validation

- Remaining recharge rows: {len(recharges)}
- Success: {status_counts.get("success", 0)}
- Failed: {status_counts.get("failed", 0)}
- Pending: {status_counts.get("pending", 0)}
- Successful recharge amount: INR {successful_amount:,.0f}

"""

# Replace previous generated section to avoid duplicates
if readme_file.exists():
    readme_text = readme_file.read_text(encoding="utf-8")
else:
    readme_text = "# TataPlay Data Cleaning\n"

section_start = "## Data Cleaning – Recharges"

if section_start in readme_text:
    readme_text = readme_text.split(section_start)[0].rstrip() + "\n"

readme_file.write_text(
    readme_text.rstrip() + "\n\n" + readme_section,
    encoding="utf-8"
)

print("\nREADME.md updated successfully.")
print("Cleaned recharges saved:", CLEAN_RECHARGES_FILE)
print("Cleaned plans saved:", CLEAN_PLANS_FILE)

