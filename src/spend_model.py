"""
Part C - Task 3: Collinearity, Ridge/Lasso spend prediction, and stability.

Run from the TataPlay project root:
    python src/spend_model.py

Input:
    data/clean/subscribers.csv

Outputs:
    outputs/spend_correlation_matrix.csv
    outputs/spend_high_correlations.csv
    outputs/spend_model_results.csv
    outputs/lasso_coefficients.csv
    outputs/coefficient_stability.csv
    outputs/coefficient_stability_summary.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

CORRELATION_FEATURES = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
]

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


def make_pipeline(model):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def regression_metrics(y_true, y_pred):
    return {
        "test_r2": r2_score(y_true, y_pred),
        "test_mae": mean_absolute_error(y_true, y_pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Ensure Part A has created "
            "data/clean/subscribers.csv."
        )

    df = pd.read_csv(INPUT_FILE)

    required = list(dict.fromkeys(
        ["churned", TARGET, *FEATURES, *CORRELATION_FEATURES]
    ))
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # (a) Correlation matrix and all pairs whose absolute correlation > 0.9.
    corr = df[CORRELATION_FEATURES].corr(method="pearson")
    corr.to_csv(OUTPUT_DIR / "spend_correlation_matrix.csv")

    high_pairs = []
    for i, col_a in enumerate(CORRELATION_FEATURES):
        for col_b in CORRELATION_FEATURES[i + 1:]:
            value = float(corr.loc[col_a, col_b])
            if abs(value) > 0.9:
                high_pairs.append({
                    "feature_1": col_a,
                    "feature_2": col_b,
                    "correlation": value,
                    "absolute_correlation": abs(value),
                })

    high_corr_df = pd.DataFrame(high_pairs).sort_values(
        "absolute_correlation", ascending=False
    )
    high_corr_df.to_csv(
        OUTPUT_DIR / "spend_high_correlations.csv", index=False
    )

    # (b) Spend model uses only non-churned subscribers.
    # Drop rows missing a model feature/target; report the actual retained count.
    active = df.loc[df["churned"].eq(0), FEATURES + [TARGET]].copy()
    for col in FEATURES + [TARGET]:
        active[col] = pd.to_numeric(active[col], errors="coerce")
    before_drop = len(active)
    active = active.dropna(subset=FEATURES + [TARGET])
    dropped_rows = before_drop - len(active)

    X = active[FEATURES]
    y = active[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    results = []

    # Ordinary least squares baseline.
    linear = make_pipeline(LinearRegression())
    linear.fit(X_train, y_train)
    linear_pred = linear.predict(X_test)
    results.append({
        "model": "LinearRegression",
        "best_alpha": np.nan,
        "best_cv_r2": np.nan,
        **regression_metrics(y_test, linear_pred),
    })

    # Ridge and Lasso: select alpha using training rows only.
    tuned_models = {}
    for model_name, estimator in [
        ("Ridge", Ridge()),
        ("Lasso", Lasso(max_iter=10000)),
    ]:
        pipeline = make_pipeline(estimator)
        search = GridSearchCV(
            estimator=pipeline,
            param_grid={"model__alpha": ALPHAS},
            cv=5,
            scoring="r2",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        prediction = best_model.predict(X_test)
        results.append({
            "model": model_name,
            "best_alpha": search.best_params_["model__alpha"],
            "best_cv_r2": search.best_score_,
            **regression_metrics(y_test, prediction),
        })
        tuned_models[model_name] = best_model

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "spend_model_results.csv", index=False)

    # (c) Lasso coefficient values are on standardised feature inputs.
    lasso_model = tuned_models["Lasso"]
    lasso_coefficients = pd.DataFrame({
        "feature": FEATURES,
        "standardised_coefficient": lasso_model.named_steps["model"].coef_,
    })
    lasso_coefficients["exactly_zero"] = (
        lasso_coefficients["standardised_coefficient"] == 0.0
    )
    lasso_coefficients.to_csv(
        OUTPUT_DIR / "lasso_coefficients.csv", index=False
    )

    # (d) Five 80% subsamples of the training rows, exactly as specified.
    stability_rows = []
    for k in range(5):
        X_sub = X_train.sample(frac=0.8, random_state=k)
        y_sub = y_train.loc[X_sub.index]

        for model_name, estimator in [
            ("LinearRegression", LinearRegression()),
            ("Ridge_alpha_30", Ridge(alpha=30)),
        ]:
            pipeline = make_pipeline(estimator)
            pipeline.fit(X_sub, y_sub)
            coefficient = float(
                pipeline.named_steps["model"].coef_[
                    FEATURES.index("hours_watched_per_week")
                ]
            )
            stability_rows.append({
                "subsample_random_state": k,
                "model": model_name,
                "hours_watched_per_week_coefficient": coefficient,
            })

    stability = pd.DataFrame(stability_rows)
    stability.to_csv(
        OUTPUT_DIR / "coefficient_stability.csv", index=False
    )

    summary = (
        stability.groupby("model")["hours_watched_per_week_coefficient"]
        .agg(
            mean_coefficient="mean",
            population_std=lambda values: np.std(values.to_numpy(), ddof=0),
            sample_std=lambda values: np.std(values.to_numpy(), ddof=1),
        )
        .reset_index()
    )
    summary.to_csv(
        OUTPUT_DIR / "coefficient_stability_summary.csv", index=False
    )

    # Clear, reproducible console report.
    print("\n(a) Correlation matrix:")
    print(corr.round(3).to_string())
    print("\nPairs with absolute correlation > 0.9:")
    if high_corr_df.empty:
        print("None")
    else:
        print(high_corr_df.to_string(index=False, formatters={
            "correlation": "{:.3f}".format,
            "absolute_correlation": "{:.3f}".format,
        }))

    print("\n(b) Spend model:")
    print(f"Non-churned rows before dropping missing values: {before_drop}")
    print(f"Rows dropped for missing model values: {dropped_rows}")
    print(f"Rows used: {len(active)}; train: {len(X_train)}; test: {len(X_test)}")
    print(results_df.to_string(index=False, formatters={
        "best_cv_r2": lambda x: "" if pd.isna(x) else f"{x:.4f}",
        "test_r2": "{:.4f}".format,
        "test_mae": "{:.2f}".format,
        "test_rmse": "{:.2f}".format,
    }))

    print("\n(c) Lasso coefficients:")
    print(lasso_coefficients.to_string(index=False, formatters={
        "standardised_coefficient": "{:.8f}".format,
    }))
    zero_features = lasso_coefficients.loc[
        lasso_coefficients["exactly_zero"], "feature"
    ].tolist()
    print(f"Exactly-zero Lasso coefficients: {zero_features}")

    print("\n(d) Coefficient stability (population standard deviation, ddof=0):")
    print(summary.to_string(index=False, formatters={
        "mean_coefficient": "{:.4f}".format,
        "population_std": "{:.4f}".format,
        "sample_std": "{:.4f}".format,
    }))

    print("\nSaved outputs:")
    for name in [
        "spend_correlation_matrix.csv",
        "spend_high_correlations.csv",
        "spend_model_results.csv",
        "lasso_coefficients.csv",
        "coefficient_stability.csv",
        "coefficient_stability_summary.csv",
    ]:
        print(f"  outputs/{name}")


if __name__ == "__main__":
    main()
