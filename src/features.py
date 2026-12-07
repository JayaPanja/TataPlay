"""Shared Part B feature engineering for TataPlay.

Both the Part B training script and Part D retention copilot import these
functions so recharge features are calculated identically in both places.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"
SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
RECHARGES_FILE = DATA_DIR / "recharges.csv"
CUTOFF_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKAGE_FEATURES = ["closure_request_logged", "next_cycle_recharge_inr"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"


def load_data():
    """Load the clean Part A CSV tables used by the original Part B workflow."""
    subscribers = pd.read_csv(SUBSCRIBERS_FILE)
    recharges = pd.read_csv(RECHARGES_FILE, parse_dates=["recharge_date"])
    print("Subscribers loaded:", len(subscribers))
    print("Recharges loaded:", len(recharges))
    return subscribers, recharges


def create_recharge_features(recharges: pd.DataFrame) -> pd.DataFrame:
    """Create the exact six-month recharge features used by Part B.

    Observation window: 2025-10-01 through 2026-03-31 inclusive.
    Counts include successful and failed transactions only; recency is based
    on the most recent successful recharge and remains missing if none exists.
    """
    recharges = recharges.copy()
    required = {"subscriber_id", "recharge_date", "status"}
    missing = required - set(recharges.columns)
    if missing:
        raise ValueError(f"Recharge table is missing columns: {sorted(missing)}")

    recharges["status"] = (
        recharges["status"].astype("string").str.strip().str.casefold()
    )
    recharges["status"] = recharges["status"].replace(
        {"successful": "success", "failure": "failed"}
    )
    start_date = CUTOFF_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)
    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"], errors="coerce"
    )
    window = recharges[
        recharges["recharge_date"].between(
            start_date, CUTOFF_DATE, inclusive="both"
        )
    ].copy()
    window["is_success"] = (window["status"] == "success").astype(int)
    window["is_failed"] = (window["status"] == "failed").astype(int)

    features = (
        window.groupby("subscriber_id")
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum"),
        )
        .reset_index()
    )
    last_success = (
        window[window["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )
    features = features.merge(last_success, on="subscriber_id", how="left")
    features["recency_days"] = (
        CUTOFF_DATE - features["last_success_date"]
    ).dt.days
    return features.drop(columns=["last_success_date"])


def build_modelling_table(
    subscribers: pd.DataFrame,
    recharge_features: pd.DataFrame,
    *,
    save: bool = True,
) -> pd.DataFrame:
    """Join subscriber data to recharge features exactly as Part B did.

    ``save=True`` preserves the original Part B side effect of writing
    outputs/modelling_table.csv. The Copilot passes ``save=False``.
    """
    modelling = subscribers.merge(
        recharge_features, on="subscriber_id", how="left"
    )
    modelling["n_success_6m"] = modelling["n_success_6m"].fillna(0).astype(int)
    modelling["n_failed_6m"] = modelling["n_failed_6m"].fillna(0).astype(int)
    modelling["recency_days"] = pd.to_numeric(
        modelling["recency_days"], errors="coerce"
    )

    for column in NUMERIC_FEATURES:
        modelling[column] = pd.to_numeric(modelling[column], errors="coerce")

    # These two columns are retained for the Part B leakage experiment.
    if "next_cycle_recharge_inr" in modelling.columns:
        modelling["next_cycle_recharge_inr"] = pd.to_numeric(
            modelling["next_cycle_recharge_inr"], errors="coerce"
        )
    if "closure_request_logged" in modelling.columns:
        modelling["closure_request_logged"] = modelling[
            "closure_request_logged"
        ].astype("object")

    if save:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_file = OUTPUT_DIR / "modelling_table.csv"
        modelling.to_csv(output_file, index=False)
        print("\nModelling table created:", output_file)
        print("Total subscribers:", len(modelling))
    return modelling


def build_feature_table(
    subscribers: pd.DataFrame,
    recharges: pd.DataFrame,
    *,
    save: bool = False,
) -> pd.DataFrame:
    """Convenience wrapper applying the shared Part B feature-building steps."""
    recharge_features = create_recharge_features(recharges)
    return build_modelling_table(subscribers, recharge_features, save=save)
