import pandas as pd
from pathlib import Path

# Resolve paths relative to the TataPlay project root.
ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "subscribers.csv"
OUTPUT_FILE = ROOT / "data" / "clean" / "subscribers.csv"

# Read the raw subscribers data.
df = pd.read_csv(INPUT_FILE)
print(f"Original rows: {len(df)}")

# 1. Remove exact duplicate rows.
df = df.drop_duplicates().copy()
print(f"Rows after removing exact duplicates: {len(df)}")

# 2. Standardise city names: trim spaces, ignore case, and apply aliases.
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

df["city"] = (
    df["city"]
    .astype("string")
    .str.strip()
    .str.casefold()
    .map(city_mapping)
)

if df["city"].isna().any():
    unknown_cities = df.loc[df["city"].isna(), "city"]
    raise ValueError(
        "City standardisation produced missing values. "
        "Check the raw city values and mapping."
    )

# 3. Standardise auto_renew values to exactly Yes / No.
# Handles common textual and boolean/numeric representations.
auto_renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "true": "Yes",
    "1": "Yes",
    "no": "No",
    "n": "No",
    "false": "No",
    "0": "No",
}

df["auto_renew"] = (
    df["auto_renew"]
    .astype("string")
    .str.strip()
    .str.casefold()
    .map(auto_renew_mapping)
)

if df["auto_renew"].isna().any():
    raise ValueError(
        "auto_renew contains missing or unrecognised values. "
        "Inspect the raw values before continuing."
    )

# 4. Convert ages outside the inclusive range 10–100 to missing.
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df.loc[~df["age"].between(10, 100), "age"] = pd.NA

# 5. Save the cleaned data without changing the raw input file.
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# 6. Print validation results against the assignment reference.
expected_city_counts = {
    "Mumbai": 524,
    "Delhi": 436,
    "Chennai": 391,
    "Bengaluru": 386,
    "Hyderabad": 262,
    "Pune": 245,
    "Kolkata": 156,
}
expected_auto_renew_counts = {"No": 1355, "Yes": 1045}

city_counts = df["city"].value_counts().reindex(
    list(expected_city_counts), fill_value=0
)
auto_renew_counts = df["auto_renew"].value_counts().reindex(
    ["No", "Yes"], fill_value=0
)

print("\n--- SUBSCRIBER CLEANING VALIDATION ---")
print(f"Clean subscriber rows: {len(df)}")

print("\nCity counts:")
print(city_counts)
print("\nAuto-renew counts:")
print(auto_renew_counts)

print(f"\nMissing age: {df['age'].isna().sum()}")
print(f"Missing payment_mode: {df['payment_mode'].isna().sum()}")

# Identify the churn column without assuming a single naming convention.
churn_column = next(
    (name for name in ("churned", "churn", "is_churned") if name in df.columns),
    None,
)

if churn_column is not None:
    churn_values = (
        df[churn_column].astype("string").str.strip().str.casefold()
    )
    churned_count = churn_values.isin(
        {"yes", "true", "1", "churned"}
    ).sum()
    churn_percentage = churned_count / len(df) * 100 if len(df) else 0
    print(f"\nChurned subscribers: {churned_count}")
    print(f"Churn percentage: {churn_percentage:.2f}%")
else:
    print("\nChurn column not found; churn statistics were not calculated.")

# Report whether the key reference counts match.
checks = {
    "2,400 cleaned rows": len(df) == 2400,
    "City counts match reference": city_counts.to_dict() == expected_city_counts,
    "Auto-renew counts match reference": auto_renew_counts.to_dict()
    == expected_auto_renew_counts,
    "104 missing ages": df["age"].isna().sum() == 104,
    "114 missing payment modes": df["payment_mode"].isna().sum() == 114,
}
if churn_column is not None:
    checks["514 churned subscribers"] = churned_count == 514
    checks["21.42% churn rate"] = round(churn_percentage, 2) == 21.42

print("\nReference checks:")
for check, passed in checks.items():
    print(f"{'PASS' if passed else 'CHECK'} - {check}")

print(f"\nCleaned file saved to: {OUTPUT_FILE}")
