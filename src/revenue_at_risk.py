"""
Part C - Revenue at Risk (2 marks).

Run from the TataPlay project root:
    python src/revenue_at_risk.py

Inputs:
    data/clean/subscribers.csv
    outputs/test_scores.csv                 (Part B)
    outputs/segments.csv                    (Part C profiling task)

Output:
    outputs/retention_priority.csv

The Ridge spend model is refitted using the Part C(b) specification:
non-churned subscribers only, the same seven predictors, 80/20 split with
random_state=42, StandardScaler + Ridge, and GridSearchCV over the specified
alpha values using 5-fold CV R². Predictions are then made for every Part B
test subscriber, including subscribers who churned.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
SUBSCRIBERS_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
TEST_SCORES_FILE = BASE_DIR / "outputs" / "test_scores.csv"
SEGMENTS_FILE = BASE_DIR / "outputs" / "segments.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]
TARGET = "next_cycle_recharge_inr"
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
TOP_N = 15


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}\n"
            "Check that Part A, Part B and the segment profiling task "
            "have been completed."
        )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in [SUBSCRIBERS_FILE, TEST_SCORES_FILE, SEGMENTS_FILE]:
        require_file(path)

    subscribers = pd.read_csv(SUBSCRIBERS_FILE)
    test_scores = pd.read_csv(TEST_SCORES_FILE)
    segments = pd.read_csv(SEGMENTS_FILE)

    required_subscriber_cols = [
        "subscriber_id", "churned", TARGET, *FEATURES
    ]
    missing = [
        col for col in required_subscriber_cols
        if col not in subscribers.columns
    ]
    if missing:
        raise ValueError(f"Missing columns in clean subscribers: {missing}")

    for col in ["subscriber_id", "churn_probability", "churned"]:
        if col not in test_scores.columns:
            raise ValueError(f"Missing column in test_scores.csv: {col}")

    for col in ["subscriber_id", "segment_name"]:
        if col not in segments.columns:
            raise ValueError(f"Missing column in segments.csv: {col}")

    if test_scores["subscriber_id"].duplicated().any():
        raise ValueError("test_scores.csv contains duplicate subscriber IDs.")
    if segments["subscriber_id"].duplicated().any():
        raise ValueError("segments.csv contains duplicate subscriber IDs.")

    # Train Ridge spend model on known next-cycle recharge outcomes for
    # non-churned subscribers only. No churned subscriber is used as a
    # training example; their next-cycle spend is predicted below.
    active = subscribers.loc[
        subscribers["churned"].eq(0), FEATURES + [TARGET]
    ].copy()

    for col in FEATURES + [TARGET]:
        active[col] = pd.to_numeric(active[col], errors="coerce")

    before_drop = len(active)
    active = active.dropna(subset=FEATURES + [TARGET])
    dropped = before_drop - len(active)

    X = active[FEATURES]
    y = active[TARGET]

    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    ridge_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge()),
    ])
    search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid={"model__alpha": ALPHAS},
        cv=5,
        scoring="r2",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    best_ridge = search.best_estimator_

    # Preserve the fitted best Ridge pipeline for reproducibility.
    model_path = OUTPUT_DIR / "ridge_spend_model.joblib"
    joblib.dump(best_ridge, model_path)

    # Join Part B test subscribers to clean source predictors and segment labels.
    test_ids = test_scores[["subscriber_id", "churn_probability", "churned"]].copy()
    test_rows = test_ids.merge(
        subscribers[["subscriber_id", *FEATURES]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )
    test_rows = test_rows.merge(
        segments[["subscriber_id", "segment_name"]],
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    if len(test_rows) != len(test_scores):
        raise ValueError("Test subscriber join changed the number of rows.")
    if test_rows[FEATURES].isna().any().any():
        bad = test_rows.loc[
            test_rows[FEATURES].isna().any(axis=1), "subscriber_id"
        ].tolist()[:10]
        raise ValueError(
            "Missing predictor values for some Part B test subscribers. "
            f"Example subscriber IDs: {bad}"
        )
    if test_rows["segment_name"].isna().any():
        raise ValueError(
            "Some test subscribers do not have a segment_name. "
            "Run the segment profiling task first."
        )
    if test_rows["churn_probability"].isna().any():
        raise ValueError("Missing churn probabilities in test_scores.csv.")

    # Predict for every test subscriber, including those who churned.
    test_rows["predicted_next_recharge_inr"] = best_ridge.predict(
        test_rows[FEATURES]
    )

    # Recharge predictions are monetary values and should not be negative.
    # Keep raw model output for audit; clamp only the value used in risk ranking.
    test_rows["predicted_next_recharge_inr"] = (
        test_rows["predicted_next_recharge_inr"].clip(lower=0)
    )
    test_rows["revenue_at_risk_inr"] = (
        test_rows["churn_probability"]
        * test_rows["predicted_next_recharge_inr"]
    )

    priority = (
        test_rows.sort_values(
            "revenue_at_risk_inr",
            ascending=False,
            kind="mergesort",
        )
        .head(TOP_N)
        [[
            "subscriber_id",
            "churn_probability",
            "predicted_next_recharge_inr",
            "revenue_at_risk_inr",
            "segment_name",
            "churned",
        ]]
        .copy()
    )

    output_path = OUTPUT_DIR / "retention_priority.csv"
    priority.to_csv(output_path, index=False)

    total_risk = priority["revenue_at_risk_inr"].sum()
    actual_churners = int(priority["churned"].sum())

    print("Ridge spend model")
    print(f"Non-churned rows before dropping missing values: {before_drop}")
    print(f"Rows dropped due to missing model values: {dropped}")
    print(f"Training rows: {len(X_train)}; holdout rows: {len(X_holdout)}")
    print(f"Best Ridge alpha: {search.best_params_['model__alpha']}")
    print(f"Best 5-fold CV R²: {search.best_score_:.4f}")
    print(f"Model saved: {model_path}")

    print(f"\nPart B test subscribers scored: {len(test_rows)}")
    print(f"Top {TOP_N} revenue-at-risk subscribers:")
    print(priority.to_string(index=False, formatters={
        "churn_probability": "{:.4f}".format,
        "predicted_next_recharge_inr": "{:.2f}".format,
        "revenue_at_risk_inr": "{:.2f}".format,
    }))
    print(f"\nSum of top-{TOP_N} revenue at risk: INR {total_risk:,.2f}")
    print(f"Actually churned among top {TOP_N}: {actual_churners}/{TOP_N}")

    if actual_churners < 9:
        print(
            "\nWARNING: Fewer than 9 of the top 15 actually churned. "
            "Check that test_scores.csv, clean subscribers.csv, and the "
            "Part B test split all refer to the same run/data."
        )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
