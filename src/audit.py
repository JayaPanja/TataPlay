"""Audit the raw TataPlay subscriber and recharge exports."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def audit_table(name: str) -> pd.DataFrame:
    path = RAW / name
    df = pd.read_csv(path)
    print(f"\n{'=' * 18} {name} {'=' * 18}")
    print(f"Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes.to_string())
    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
    })
    print("\nMissing values by column:")
    print(missing.to_string())
    return df


def main() -> None:
    subscribers = audit_table("subscribers.csv")
    recharges = audit_table("recharges.csv")

    print("\nREFERENCE AUDIT CHECKS")
    print("Subscribers rows:", len(subscribers))
    print("Subscriber exact duplicates:", subscribers.duplicated().sum())
    print("Distinct subscriber_id:", subscribers["subscriber_id"].nunique())
    print("Blank age:", subscribers["age"].isna().sum())
    age = pd.to_numeric(subscribers["age"], errors="coerce")
    print("Age outside 10-100:", ((age < 10) | (age > 100)).sum())
    print("Blank payment_mode:", subscribers["payment_mode"].isna().sum())
    print("Distinct raw city spellings:", subscribers["city"].nunique())
    print("Distinct raw auto_renew spellings:", subscribers["auto_renew"].nunique())
    print("Blank next_cycle_recharge_inr:", subscribers["next_cycle_recharge_inr"].isna().sum())

    subscriber_ids = set(subscribers["subscriber_id"].dropna())
    amount = pd.to_numeric(recharges["amount_inr"], errors="coerce")
    print("\nRecharges rows:", len(recharges))
    print("Recharge exact duplicates:", recharges.duplicated().sum())
    print("Distinct recharge_id:", recharges["recharge_id"].nunique())
    print("Non-numeric amount_inr:", amount.isna().sum())
    print("Distinct raw status spellings:", recharges["status"].nunique())
    print("Unknown subscriber_id rows:", (~recharges["subscriber_id"].isin(subscriber_ids)).sum())


if __name__ == "__main__":
    main()
