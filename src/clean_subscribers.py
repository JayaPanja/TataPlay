
from pathlib import Path
import pandas as pd

# File locations
INPUT_FILE = Path("data/subscribers.csv")
OUTPUT_FILE = Path("data/cleaned/subscribers_clean.csv")

# Read raw data
df = pd.read_csv(INPUT_FILE)

# 1. Remove exact duplicate rows
df = df.drop_duplicates().copy()

# 2. Standardise city names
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

# 3. Standardise auto_renew to Yes / No
renew_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}

df["auto_renew"] = (
    df["auto_renew"]
    .astype("string")
    .str.strip()
    .str.casefold()
    .map(renew_mapping)
)

# 4. Convert age to numeric and invalidate ages outside 10–100
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df.loc[~df["age"].between(10, 100), "age"] = pd.NA

# 5. Create output directory and save cleaned data
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# 6. Display validation results
print("Cleaned subscribers shape:", df.shape)

print("\nCity distribution:")
print(df["city"].value_counts().to_string())

print("\nAuto-renew distribution:")
print(df["auto_renew"].value_counts().to_string())

print("\nMissing values:")
print(df[["age", "payment_mode"]].isna().sum().to_string())

print("\nChurned subscribers:", int(df["churned"].sum()))
print(
    "Churn percentage:",
    round(df["churned"].mean() * 100, 2),
    "%"
)

# 7. Validate against assignment reference figures
expected_cities = {
    "Mumbai": 524,
    "Delhi": 436,
    "Chennai": 391,
    "Bengaluru": 386,
    "Hyderabad": 262,
    "Pune": 245,
    "Kolkata": 156,
}

assert len(df) == 2400
assert df["city"].value_counts().to_dict() == expected_cities
assert df["auto_renew"].value_counts().to_dict() == {
    "No": 1355,
    "Yes": 1045,
}
assert df["age"].isna().sum() == 104
assert df["payment_mode"].isna().sum() == 114
assert int(df["churned"].sum()) == 514

print("\nAll cleaning reference checks passed.")
print("Cleaned file saved to:", OUTPUT_FILE)
