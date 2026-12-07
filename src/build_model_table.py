
import sqlite3
import joblib
import re
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from scipy import sparse

from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# =====================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
RECHARGES_FILE = DATA_DIR / "recharges.csv"

CUTOFF_DATE = pd.Timestamp("2026-03-31")

TARGET = "churned"


# =====================================================
# 2. DEFINE MODEL FEATURES
# =====================================================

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
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

LEAKAGE_FEATURES = [
    "closure_request_logged",
    "next_cycle_recharge_inr"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# =====================================================
# 3. LOAD CLEAN DATA
# =====================================================

def load_data():

    subscribers = pd.read_csv(SUBSCRIBERS_FILE)

    recharges = pd.read_csv(
        RECHARGES_FILE,
        parse_dates=["recharge_date"]
    )

    print("Subscribers loaded:", len(subscribers))
    print("Recharges loaded:", len(recharges))

    return subscribers, recharges


# =====================================================
# 4. CREATE RECHARGE FEATURES
# =====================================================

def create_recharge_features(recharges):

    recharges = recharges.copy()

    # Normalise transaction status
    recharges["status"] = (
        recharges["status"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    recharges["status"] = recharges["status"].replace({
        "successful": "success",
        "failure": "failed"
    })

    # Observation window: October 1, 2025 to March 31, 2026
    start_date = CUTOFF_DATE - pd.DateOffset(months=6) + pd.Timedelta(days=1)

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce"
    )

    window = recharges[
        recharges["recharge_date"].between(
            start_date,
            CUTOFF_DATE,
            inclusive="both"
        )
    ].copy()

    # Count successful and failed recharges
    window["is_success"] = (
        window["status"] == "success"
    ).astype(int)

    window["is_failed"] = (
        window["status"] == "failed"
    ).astype(int)

    features = (
        window.groupby("subscriber_id")
        .agg(
            n_success_6m=("is_success", "sum"),
            n_failed_6m=("is_failed", "sum")
        )
        .reset_index()
    )

    # Find last successful recharge date
    last_success = (
        window[window["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .reset_index(name="last_success_date")
    )

    features = features.merge(
        last_success,
        on="subscriber_id",
        how="left"
    )

    # Calculate recency in days
    features["recency_days"] = (
        CUTOFF_DATE - features["last_success_date"]
    ).dt.days

    features = features.drop(
        columns=["last_success_date"]
    )

    return features


# =====================================================
# 5. BUILD MODELLING TABLE
# =====================================================

def build_modelling_table(subscribers, recharge_features):

    modelling = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left"
    )

    # Subscribers without recharge rows get zero counts
    modelling["n_success_6m"] = (
        modelling["n_success_6m"].fillna(0)
    )

    modelling["n_failed_6m"] = (
        modelling["n_failed_6m"].fillna(0)
    )

    modelling["n_success_6m"] = (
        modelling["n_success_6m"].astype(int)
    )

    modelling["n_failed_6m"] = (
        modelling["n_failed_6m"].astype(int)
    )

    # Keep recency missing where there is no successful recharge
    modelling["recency_days"] = pd.to_numeric(
        modelling["recency_days"],
        errors="coerce"
    )

    # Convert numeric features to numeric data types
    for column in NUMERIC_FEATURES:
        modelling[column] = pd.to_numeric(
            modelling[column],
            errors="coerce"
        )

    # Keep leakage columns for the controlled experiment
    modelling["next_cycle_recharge_inr"] = pd.to_numeric(
        modelling["next_cycle_recharge_inr"],
        errors="coerce"
    )

    modelling["closure_request_logged"] = (
        modelling["closure_request_logged"].astype("object")
    )

    # Save the modelling table without filling missing values
    output_file = OUTPUT_DIR / "modelling_table.csv"

    modelling.to_csv(output_file, index=False)

    print("\nModelling table created:", output_file)
    print("Total subscribers:", len(modelling))

    return modelling


# =====================================================
# 6. VALIDATE MODELLING TABLE
# =====================================================

def validate_modelling_table(modelling):

    print("\n--- MODELLING TABLE VALIDATION ---")

    assert len(modelling) == 2400

    missing_recency = modelling["recency_days"].isna().sum()

    print("Missing recency_days:", missing_recency)

    assert missing_recency == 76, (
        f"Expected 76 missing recency values, got {missing_recency}"
    )

    print("\nNumeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))

    assert len(NUMERIC_FEATURES) == 12
    assert len(CATEGORICAL_FEATURES) == 4

    assert set(ALL_FEATURES).issubset(modelling.columns)

    print("\nModelling table validation passed!")


# =====================================================
# 7. SPLIT DATA INTO TRAIN, VALIDATION AND TEST
# =====================================================

def split_data(modelling):

    X = modelling[ALL_FEATURES]
    y = modelling[TARGET].astype(int)

    # First split: 80% development, 20% test
    X_development, X_test, y_development, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            stratify=y,
            random_state=42
        )
    )

    # Second split: 75% train, 25% validation
    X_train, X_validation, y_train, y_validation = (
        train_test_split(
            X_development,
            y_development,
            test_size=0.25,
            stratify=y_development,
            random_state=42
        )
    )

    print("\n--- DATA SPLIT RESULTS ---")

    print(
        f"Training: {len(X_train)} rows, "
        f"{int(y_train.sum())} churners"
    )

    print(
        f"Validation: {len(X_validation)} rows, "
        f"{int(y_validation.sum())} churners"
    )

    print(
        f"Test: {len(X_test)} rows, "
        f"{int(y_test.sum())} churners"
    )

    # Validate reference results
    assert len(X_train) == 1440
    assert len(X_validation) == 480
    assert len(X_test) == 480

    assert int(y_train.sum()) == 308
    assert int(y_validation.sum()) == 103
    assert int(y_test.sum()) == 103

    # Save subscriber split assignments
    assignments = pd.DataFrame({
        "subscriber_id": modelling["subscriber_id"],
        "split": "unassigned"
    })

    assignments.loc[X_train.index, "split"] = "train"
    assignments.loc[X_validation.index, "split"] = "validation"
    assignments.loc[X_test.index, "split"] = "test"

    assignments.to_csv(
        OUTPUT_DIR / "split_assignments.csv",
        index=False
    )

    print("\nAll split validations passed!")

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    )


# =====================================================
# 8. BUILD PREPROCESSING PIPELINES
# =====================================================

def build_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES
):
    """Create preprocessing that can be fitted on training data only."""

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ]
    )


def build_model_pipeline(preprocessor, classifier):
    """Put a cloned preprocessor and classifier into one model pipeline."""

    return Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])


def build_pipeline(numeric_features, categorical_features):
    """Build a Random Forest pipeline for the leakage comparison."""

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features
    )

    return build_model_pipeline(
        preprocessor,
        RandomForestClassifier(n_estimators=100, random_state=42)
    )


# =====================================================
# 9. TASK 3: PREPROCESSING WITHOUT DATA LEAKAGE
# =====================================================

def preprocess_and_validate(
    X_train,
    X_validation,
    X_test,
    modelling
):
    print("\n" + "=" * 60)
    print("TASK 3: PREPROCESSING WITHOUT LEAKAGE")
    print("=" * 60)

    preprocessor = build_preprocessor()

    # Fit preprocessing ONLY on training rows.
    X_train_transformed = preprocessor.fit_transform(X_train)

    # Validation and test rows are transformed using training parameters.
    X_validation_transformed = preprocessor.transform(X_validation)
    X_test_transformed = preprocessor.transform(X_test)

    # 1. Number of output columns
    feature_names = preprocessor.get_feature_names_out()
    output_columns = len(feature_names)

    print("\nNumber of output columns:", output_columns)
    assert output_columns == 31, (
        f"Expected 31 output columns, got {output_columns}"
    )

    # 2. Median age learned by the training-set imputer
    numeric_pipeline = preprocessor.named_transformers_["numeric"]
    imputer = numeric_pipeline.named_steps["imputer"]

    age_index = NUMERIC_FEATURES.index("age")
    learned_age_median = float(imputer.statistics_[age_index])

    print("Learned median age:", learned_age_median)
    assert learned_age_median == 38.0, (
        f"Expected training median age 38.0, got {learned_age_median}"
    )

    # 3. Training scaler mean compared with the full-data mean
    scaler = numeric_pipeline.named_steps["scaler"]
    tenure_index = NUMERIC_FEATURES.index("tenure_months")

    learned_tenure_mean = float(scaler.mean_[tenure_index])
    full_data_tenure_mean = float(modelling["tenure_months"].mean())

    print(
        "Training scaler tenure mean:",
        round(learned_tenure_mean, 2)
    )
    print(
        "Full-data tenure mean:",
        round(full_data_tenure_mean, 2)
    )

    assert round(learned_tenure_mean, 2) == 22.65, (
        "Training scaler mean for tenure_months does not match "
        f"the expected 22.65: {learned_tenure_mean:.2f}"
    )
    assert round(full_data_tenure_mean, 2) == 22.46, (
        "Full-data mean for tenure_months does not match "
        f"the expected 22.46: {full_data_tenure_mean:.2f}"
    )

    # 4. Confirm no missing values remain after transformation
    def count_missing(matrix):
        if sparse.issparse(matrix):
            return int(np.isnan(matrix.data).sum())
        return int(np.isnan(matrix).sum())

    train_missing = count_missing(X_train_transformed)
    validation_missing = count_missing(X_validation_transformed)
    test_missing = count_missing(X_test_transformed)

    print("\nMissing values after transformation:")
    print("Training:", train_missing)
    print("Validation:", validation_missing)
    print("Test:", test_missing)

    assert train_missing == 0
    assert validation_missing == 0
    assert test_missing == 0

    print("\nAll preprocessing validations passed!")

    # Save the requested preprocessing summary
    summary = pd.DataFrame({
        "metric": [
            "output_columns",
            "learned_median_age",
            "training_scaler_mean_tenure",
            "full_data_mean_tenure",
            "training_missing_after_transform",
            "validation_missing_after_transform",
            "test_missing_after_transform"
        ],
        "value": [
            output_columns,
            learned_age_median,
            learned_tenure_mean,
            full_data_tenure_mean,
            train_missing,
            validation_missing,
            test_missing
        ]
    })

    summary.to_csv(
        OUTPUT_DIR / "preprocessing_summary.csv",
        index=False
    )

    return (
        preprocessor,
        X_train_transformed,
        X_validation_transformed,
        X_test_transformed
    )


# =====================================================
# 10. RUN LEAKAGE EXPERIMENT
# =====================================================

def run_leakage_experiment(
    modelling,
    X_train,
    X_validation,
    y_train,
    y_validation
):
    # Add the two columns that are not available at prediction time.
    leaky_features = ALL_FEATURES + LEAKAGE_FEATURES
    leaky_categorical = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leaky_numeric = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]

    experiments = [
        {
            "name": "Without Leakage",
            "features": ALL_FEATURES,
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES
        },
        {
            "name": "With Leakage",
            "features": leaky_features,
            "numeric": leaky_numeric,
            "categorical": leaky_categorical
        }
    ]

    results = []

    for experiment in experiments:
        print("\nTraining:", experiment["name"])

        pipeline = build_pipeline(
            experiment["numeric"],
            experiment["categorical"]
        )

        # The pipeline fits imputation, scaling, encoding and model
        # using training rows only.
        X_train_experiment = modelling.loc[
            X_train.index, experiment["features"]
        ]
        X_validation_experiment = modelling.loc[
            X_validation.index, experiment["features"]
        ]

        pipeline.fit(X_train_experiment, y_train)
        predictions = pipeline.predict(X_validation_experiment)

        accuracy = accuracy_score(y_validation, predictions)
        churn_f1 = f1_score(y_validation, predictions, pos_label=1)

        results.append({
            "experiment": experiment["name"],
            "accuracy": round(accuracy, 3),
            "churn_f1": round(churn_f1, 3)
        })

        print("Accuracy:", round(accuracy, 3))
        print("Churn F1:", round(churn_f1, 3))

    results_df = pd.DataFrame(results)
    results_df.to_csv(
        OUTPUT_DIR / "leakage_comparison.csv",
        index=False
    )

    return results_df



# =====================================================
# 11. TASK 4: BASELINE, SIMPLE MODELS AND OVERFITTING
# =====================================================

def run_baseline_and_overfitting_experiments(
    preprocessor,
    X_train,
    X_validation,
    y_train,
    y_validation
):
    """Evaluate baseline/models and sweep decision-tree max_depth."""

    print("\n" + "=" * 60)
    print("TASK 4: BASELINE, SIMPLE MODELS AND OVERFITTING")
    print("=" * 60)

    # -------------------------------------------------
    # 1. Majority-class baseline: predict that everyone stays (0).
    # -------------------------------------------------
    baseline_predictions = np.zeros(len(y_validation), dtype=int)
    baseline_accuracy = accuracy_score(y_validation, baseline_predictions)
    baseline_f1 = f1_score(
        y_validation, baseline_predictions, pos_label=1, zero_division=0
    )

    print("\nMajority-class baseline (always stays)")
    print("Validation accuracy:", round(baseline_accuracy, 3))
    print("Validation churn F1:", round(baseline_f1, 3))

    rows = [{
        "model": "Majority baseline (always stays)",
        "training_accuracy": np.nan,
        "validation_accuracy": round(baseline_accuracy, 3),
        "validation_precision": 0.0,
        "validation_recall": 0.0,
        "validation_churn_f1": round(baseline_f1, 3)
    }]

    # -------------------------------------------------
    # 2. Logistic regression: report all validation metrics.
    # -------------------------------------------------
    logistic_pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000)
    )
    logistic_pipeline.fit(X_train, y_train)
    logistic_predictions = logistic_pipeline.predict(X_validation)

    logistic_accuracy = accuracy_score(y_validation, logistic_predictions)
    logistic_precision = precision_score(
        y_validation, logistic_predictions, pos_label=1, zero_division=0
    )
    logistic_recall = recall_score(
        y_validation, logistic_predictions, pos_label=1, zero_division=0
    )
    logistic_f1 = f1_score(
        y_validation, logistic_predictions, pos_label=1, zero_division=0
    )

    print("\nLogistic Regression (max_iter=1000)")
    print("Validation accuracy:", round(logistic_accuracy, 3))
    print("Validation precision:", round(logistic_precision, 3))
    print("Validation recall:", round(logistic_recall, 3))
    print("Validation churn F1:", round(logistic_f1, 3))

    rows.append({
        "model": "Logistic Regression",
        "training_accuracy": logistic_pipeline.score(X_train, y_train),
        "validation_accuracy": round(logistic_accuracy, 3),
        "validation_precision": round(logistic_precision, 3),
        "validation_recall": round(logistic_recall, 3),
        "validation_churn_f1": round(logistic_f1, 3)
    })

    # -------------------------------------------------
    # 3. Unrestricted decision tree and default random forest.
    # -------------------------------------------------
    classifiers = [
        ("Unrestricted Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Random Forest", RandomForestClassifier(
            n_estimators=100, random_state=42
        ))
    ]

    for model_name, classifier in classifiers:
        pipeline = build_model_pipeline(preprocessor, classifier)
        pipeline.fit(X_train, y_train)

        train_accuracy = accuracy_score(
            y_train, pipeline.predict(X_train)
        )
        validation_predictions = pipeline.predict(X_validation)
        validation_accuracy = accuracy_score(
            y_validation, validation_predictions
        )
        validation_precision = precision_score(
            y_validation, validation_predictions,
            pos_label=1, zero_division=0
        )
        validation_recall = recall_score(
            y_validation, validation_predictions,
            pos_label=1, zero_division=0
        )
        validation_f1 = f1_score(
            y_validation, validation_predictions,
            pos_label=1, zero_division=0
        )

        print(f"\n{model_name}")
        print("Training accuracy:", round(train_accuracy, 3))
        print("Validation accuracy:", round(validation_accuracy, 3))
        print("Validation churn F1:", round(validation_f1, 3))

        rows.append({
            "model": model_name,
            "training_accuracy": round(train_accuracy, 3),
            "validation_accuracy": round(validation_accuracy, 3),
            "validation_precision": round(validation_precision, 3),
            "validation_recall": round(validation_recall, 3),
            "validation_churn_f1": round(validation_f1, 3)
        })

    model_results = pd.DataFrame(rows)
    model_results.to_csv(
        OUTPUT_DIR / "baseline_model_results.csv", index=False
    )

    print("\n--- BASELINE AND MODEL COMPARISON ---")
    print(model_results.to_string(index=False))

    # -------------------------------------------------
    # 4. Decision-tree max_depth sweep from 1 through 10.
    # -------------------------------------------------
    depth_rows = []

    for depth in range(1, 11):
        tree_pipeline = build_model_pipeline(
            preprocessor,
            DecisionTreeClassifier(max_depth=depth, random_state=42)
        )
        tree_pipeline.fit(X_train, y_train)

        train_predictions = tree_pipeline.predict(X_train)
        validation_predictions = tree_pipeline.predict(X_validation)

        train_accuracy = accuracy_score(y_train, train_predictions)
        validation_f1 = f1_score(
            y_validation, validation_predictions,
            pos_label=1, zero_division=0
        )

        depth_rows.append({
            "max_depth": depth,
            "training_accuracy": round(train_accuracy, 3),
            "validation_churn_f1": round(validation_f1, 3)
        })

    depth_results = pd.DataFrame(depth_rows)
    depth_results.to_csv(
        OUTPUT_DIR / "decision_tree_depth_sweep.csv", index=False
    )

    best_row = depth_results.loc[
        depth_results["validation_churn_f1"].idxmax()
    ]

    print("\n--- DECISION TREE DEPTH SWEEP ---")
    print(depth_results.to_string(index=False))
    print(
        "\nBest max_depth:", int(best_row["max_depth"]),
        "| Validation churn F1:", best_row["validation_churn_f1"]
    )

    return model_results, depth_results



# =====================================================
# 12. TASK 5: HYPERPARAMETER TUNING WITH CROSS-VALIDATION
# =====================================================

def run_cross_validation_tuning(preprocessor, X_train, y_train):
    """Tune Logistic Regression and Random Forest using training rows only."""

    print("\n" + "=" * 60)
    print("TASK 5: HYPERPARAMETER TUNING WITH CROSS-VALIDATION")
    print("=" * 60)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Logistic Regression: 5 candidate C values x 5 folds = 25 CV fits.
    logistic_pipeline = build_model_pipeline(
        preprocessor,
        LogisticRegression(max_iter=1000)
    )
    logistic_grid = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False
    )
    logistic_grid.fit(X_train, y_train)

    logistic_best_index = logistic_grid.best_index_
    logistic_mean_f1 = float(logistic_grid.cv_results_["mean_test_score"][logistic_best_index])
    logistic_std_f1 = float(logistic_grid.cv_results_["std_test_score"][logistic_best_index])

    # Random Forest: 3 x 5 x 3 = 45 candidates; 45 x 5 = 225 CV fits.
    forest_pipeline = build_model_pipeline(
        preprocessor,
        RandomForestClassifier(random_state=42)
    )
    forest_param_grid = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5]
    }
    forest_grid = GridSearchCV(
        estimator=forest_pipeline,
        param_grid=forest_param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False
    )
    forest_grid.fit(X_train, y_train)

    forest_best_index = forest_grid.best_index_
    forest_mean_f1 = float(forest_grid.cv_results_["mean_test_score"][forest_best_index])
    forest_std_f1 = float(forest_grid.cv_results_["std_test_score"][forest_best_index])

    print("\\nLogistic Regression tuning")
    print("Parameter combinations:", len(logistic_grid.cv_results_["params"]))
    print("Cross-validation fits:", len(logistic_grid.cv_results_["params"]) * cv.get_n_splits())
    print("Best parameters:", logistic_grid.best_params_)
    print(f"Best mean CV F1: {logistic_mean_f1:.3f}")
    print(f"CV F1 standard deviation: {logistic_std_f1:.3f}")

    print("\\nRandom Forest tuning")
    print("Parameter combinations:", len(forest_grid.cv_results_["params"]))
    print("Cross-validation fits:", len(forest_grid.cv_results_["params"]) * cv.get_n_splits())
    print("Best parameters:", forest_grid.best_params_)
    print(f"Best mean CV F1: {forest_mean_f1:.3f}")
    print(f"CV F1 standard deviation: {forest_std_f1:.3f}")
    print("Note: GridSearchCV refits the best estimator once after cross-validation.")

    summary = pd.DataFrame([
        {
            "model": "Logistic Regression",
            "parameter_combinations": len(logistic_grid.cv_results_["params"]),
            "cv_fits": len(logistic_grid.cv_results_["params"]) * cv.get_n_splits(),
            "best_parameters": str(logistic_grid.best_params_),
            "best_mean_cv_f1": logistic_mean_f1,
            "cv_f1_std": logistic_std_f1
        },
        {
            "model": "Random Forest",
            "parameter_combinations": len(forest_grid.cv_results_["params"]),
            "cv_fits": len(forest_grid.cv_results_["params"]) * cv.get_n_splits(),
            "best_parameters": str(forest_grid.best_params_),
            "best_mean_cv_f1": forest_mean_f1,
            "cv_f1_std": forest_std_f1
        }
    ])

    summary.to_csv(OUTPUT_DIR / "cv_tuning_results.csv", index=False)

    # Save every candidate's mean/std F1 to make the search auditable.
    logistic_candidates = pd.DataFrame(logistic_grid.cv_results_)
    logistic_candidates.insert(0, "model", "Logistic Regression")
    forest_candidates = pd.DataFrame(forest_grid.cv_results_)
    forest_candidates.insert(0, "model", "Random Forest")
    pd.concat([logistic_candidates, forest_candidates], ignore_index=True, sort=False).to_csv(
        OUTPUT_DIR / "cv_tuning_candidates.csv", index=False
    )

    print("\\nSaved:", OUTPUT_DIR / "cv_tuning_results.csv")
    print("Saved:", OUTPUT_DIR / "cv_tuning_candidates.csv")

    return logistic_grid, forest_grid, summary




# =====================================================
# 13. TASK 7: COST-BASED THRESHOLD SELECTION AND TEST EVALUATION
# =====================================================

COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def calculate_cost(y_true, predictions):
    """Return total business cost from missed churners and needless offers."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    total_cost = (
        COST_MISSED_CHURNER * fn
        + COST_NEEDLESS_OFFER * fp
    )
    return int(tn), int(fp), int(fn), int(tp), int(total_cost)


def run_cost_threshold_evaluation(
    logistic_grid,
    forest_grid,
    X_validation,
    y_validation,
    X_test,
    y_test
):
    """Choose thresholds using validation cost, then evaluate once on test."""

    print("\n" + "=" * 68)
    print("TASK 7: COST-BASED THRESHOLD SELECTION AND FINAL TEST EVALUATION")
    print("=" * 68)

    tuned_models = {
        "Logistic Regression": logistic_grid.best_estimator_,
        "Random Forest": forest_grid.best_estimator_
    }

    validation_curve_rows = []
    selected_threshold_rows = []
    selected_thresholds = {}

    # Threshold selection is performed exclusively on validation data.
    for model_name, model in tuned_models.items():
        validation_probabilities = model.predict_proba(X_validation)[:, 1]

        for threshold in THRESHOLDS:
            validation_predictions = (
                validation_probabilities >= threshold
            ).astype(int)

            tn, fp, fn, tp, total_cost = calculate_cost(
                y_validation, validation_predictions
            )

            validation_curve_rows.append({
                "model": model_name,
                "threshold": float(threshold),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "accuracy": accuracy_score(
                    y_validation, validation_predictions
                ),
                "precision": precision_score(
                    y_validation, validation_predictions,
                    pos_label=1, zero_division=0
                ),
                "recall": recall_score(
                    y_validation, validation_predictions,
                    pos_label=1, zero_division=0
                ),
                "f1": f1_score(
                    y_validation, validation_predictions,
                    pos_label=1, zero_division=0
                ),
                "total_cost_inr": total_cost
            })

        model_curve = pd.DataFrame([
            row for row in validation_curve_rows
            if row["model"] == model_name
        ])
        # If several thresholds tie for minimum cost, choose the lowest
        # threshold deterministically and retain the full curve in the CSV.
        best_row = model_curve.sort_values(
            ["total_cost_inr", "threshold"], ascending=[True, True]
        ).iloc[0]
        chosen_threshold = float(best_row["threshold"])
        selected_thresholds[model_name] = chosen_threshold

        selected_threshold_rows.append({
            "model": model_name,
            "chosen_threshold": chosen_threshold,
            "validation_cost_inr": int(best_row["total_cost_inr"]),
            "validation_accuracy": float(best_row["accuracy"]),
            "validation_precision": float(best_row["precision"]),
            "validation_recall": float(best_row["recall"]),
            "validation_f1": float(best_row["f1"])
        })

    validation_curve_df = pd.DataFrame(validation_curve_rows)
    validation_selection_df = pd.DataFrame(selected_threshold_rows)

    validation_curve_df.to_csv(
        OUTPUT_DIR / "validation_threshold_cost_curve.csv", index=False
    )
    validation_selection_df.to_csv(
        OUTPUT_DIR / "validation_threshold_selection.csv", index=False
    )

    print("\n--- CHEAPEST VALIDATION THRESHOLD PER MODEL ---")
    print(validation_selection_df.to_string(index=False))
    print("\nSaved validation_threshold_cost_curve.csv")
    print("Saved validation_threshold_selection.csv")

    # The selected thresholds are now frozen. Each tuned model is applied
    # once to the held-out test set; no test result changes the threshold.
    test_rows = []
    for model_name, model in tuned_models.items():
        threshold = selected_thresholds[model_name]
        test_probabilities = model.predict_proba(X_test)[:, 1]
        test_predictions = (test_probabilities >= threshold).astype(int)

        tn, fp, fn, tp, total_cost = calculate_cost(
            y_test, test_predictions
        )
        precision = precision_score(
            y_test, test_predictions, pos_label=1, zero_division=0
        )
        recall = recall_score(
            y_test, test_predictions, pos_label=1, zero_division=0
        )
        churn_f1 = f1_score(
            y_test, test_predictions, pos_label=1, zero_division=0
        )

        test_rows.append({
            "policy": model_name,
            "threshold": threshold,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "precision": precision,
            "recall": recall,
            "f1": churn_f1,
            "total_cost_inr": total_cost
        })

    # Reference policies calculated on the same test population.
    test_churners = int(np.asarray(y_test).sum())
    test_non_churners = int(len(y_test) - test_churners)

    # No action: predict that everyone stays; all churners are missed.
    no_action_predictions = np.zeros(len(y_test), dtype=int)
    tn, fp, fn, tp, total_cost = calculate_cost(
        y_test, no_action_predictions
    )
    test_rows.append({
        "policy": "No action",
        "threshold": np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision_score(
            y_test, no_action_predictions, pos_label=1, zero_division=0
        ),
        "recall": recall_score(
            y_test, no_action_predictions, pos_label=1, zero_division=0
        ),
        "f1": f1_score(
            y_test, no_action_predictions, pos_label=1, zero_division=0
        ),
        "total_cost_inr": total_cost
    })

    # Offer everybody: every non-churner receives an unnecessary offer.
    everyone_predictions = np.ones(len(y_test), dtype=int)
    tn, fp, fn, tp, total_cost = calculate_cost(
        y_test, everyone_predictions
    )
    test_rows.append({
        "policy": "Offer everybody",
        "threshold": np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision_score(
            y_test, everyone_predictions, pos_label=1, zero_division=0
        ),
        "recall": recall_score(
            y_test, everyone_predictions, pos_label=1, zero_division=0
        ),
        "f1": f1_score(
            y_test, everyone_predictions, pos_label=1, zero_division=0
        ),
        "total_cost_inr": total_cost
    })

    test_results_df = pd.DataFrame(test_rows)
    test_results_df.to_csv(
        OUTPUT_DIR / "test_cost_evaluation.csv", index=False
    )

    print("\nTest population:", len(y_test))
    print("Test churners:", test_churners)
    print("Test non-churners:", test_non_churners)
    print("No-action reference cost (INR):", COST_MISSED_CHURNER * test_churners)
    print("Offer-everybody reference cost (INR):", COST_NEEDLESS_OFFER * test_non_churners)
    print("\n--- FINAL TEST-SET COST EVALUATION ---")
    print(test_results_df.to_string(index=False))
    print("\nSaved:", OUTPUT_DIR / "test_cost_evaluation.csv")

    # Select strictly from validation cost, not from test performance.
    validation_winner = validation_selection_df.sort_values(
        ["validation_cost_inr", "model"], ascending=[True, True]
    ).iloc[0]
    selected_model_name = str(validation_winner["model"])
    selected_test_row = test_results_df.loc[
        test_results_df["policy"] == selected_model_name
    ].iloc[0]

    no_action_cost = COST_MISSED_CHURNER * test_churners
    maximum_allowed_cost = 0.60 * no_action_cost
    passes_cost = selected_test_row["total_cost_inr"] <= maximum_allowed_cost
    passes_recall = selected_test_row["recall"] >= 0.55
    passes_f1 = selected_test_row["f1"] >= 0.50

    print("\n--- MODEL SELECTION ---")
    print("Selected using lowest validation cost:", selected_model_name)
    print("Validation cost (INR):", int(validation_winner["validation_cost_inr"]))
    print("Selected model test cost (INR):", int(selected_test_row["total_cost_inr"]))
    print("Maximum permitted test cost (INR):", int(maximum_allowed_cost))
    print(f"Test recall: {selected_test_row['recall']:.3f} (minimum 0.550)")
    print(f"Test F1: {selected_test_row['f1']:.3f} (minimum 0.500)")
    print("Cost requirement:", "PASS" if passes_cost else "FAIL")
    print("Recall requirement:", "PASS" if passes_recall else "FAIL")
    print("F1 requirement:", "PASS" if passes_f1 else "FAIL")

    # A concise, data-grounded 3-5 sentence rationale. Test metrics are
    # reported for acceptance only; they are not used to select the model.
    other_name = (
        "Random Forest" if selected_model_name == "Logistic Regression"
        else "Logistic Regression"
    )
    other_validation_cost = int(
        validation_selection_df.loc[
            validation_selection_df["model"] == other_name,
            "validation_cost_inr"
        ].iloc[0]
    )
    winning_validation_cost = int(validation_winner["validation_cost_inr"])
    winning_validation_accuracy = float(validation_winner["validation_accuracy"])
    other_validation_accuracy = float(
        validation_selection_df.loc[
            validation_selection_df["model"] == other_name,
            "validation_accuracy"
        ].iloc[0]
    )

    if selected_model_name == "Logistic Regression":
        rationale = (
            f"Logistic Regression is selected because it has the lower validation cost "
            f"(INR {winning_validation_cost:,}, compared with INR {other_validation_cost:,} "
            f"for Random Forest), with validation accuracy of {winning_validation_accuracy:.3f} "
            f"versus {other_validation_accuracy:.3f}. Its coefficients and direction of "
            f"influence are generally easier for the retention desk to explain, although it "
            f"may capture fewer complex interactions than Random Forest. This is a practical "
            f"balance of business cost, predictive accuracy and interpretability; the model "
            f"was selected using validation cost, not the held-out test results."
        )
    else:
        rationale = (
            f"Random Forest is selected because it has the lower validation cost "
            f"(INR {winning_validation_cost:,}, compared with INR {other_validation_cost:,} "
            f"for Logistic Regression), with validation accuracy of {winning_validation_accuracy:.3f} "
            f"versus {other_validation_accuracy:.3f}. It can capture non-linear relationships "
            f"and feature interactions, which can improve predictive performance, but its "
            f"individual decisions are less straightforward to explain than Logistic Regression. "
            f"The retention desk should therefore receive the key contributing factors with "
            f"each alert; selection is based on validation cost, not test results."
        )

    print("\n--- ASSIGNMENT MODEL JUSTIFICATION ---")
    print(rationale)

    selection_record = pd.DataFrame([{
        "selected_model": selected_model_name,
        "selected_threshold": selected_thresholds[selected_model_name],
        "validation_cost_inr": winning_validation_cost,
        "test_cost_inr": int(selected_test_row["total_cost_inr"]),
        "test_no_action_cost_inr": int(no_action_cost),
        "test_cost_limit_inr": int(maximum_allowed_cost),
        "test_recall": float(selected_test_row["recall"]),
        "test_f1": float(selected_test_row["f1"]),
        "cost_requirement_pass": bool(passes_cost),
        "recall_requirement_pass": bool(passes_recall),
        "f1_requirement_pass": bool(passes_f1),
        "assignment_justification": rationale
    }])
    selection_record.to_csv(
        OUTPUT_DIR / "selected_model_decision.csv", index=False
    )

    return validation_curve_df, validation_selection_df, test_results_df, selection_record


# =====================================================
# 15. TASK 8: EXPLAIN, PERSIST AND SCORE THE SELECTED MODEL
# =====================================================

def explain_persist_and_score(
    logistic_grid,
    forest_grid,
    selected_model_decision,
    modelling,
    X_test,
    y_test
):
    # Explain tuned models, persist the validation-selected pipeline and score test rows.

    print("\n" + "=" * 68)
    print("TASK 8: EXPLAIN, PERSIST AND SCORE")
    print("=" * 68)

    # Five most important Random Forest features, using pipeline names.
    best_forest = forest_grid.best_estimator_
    forest_preprocessor = best_forest.named_steps["preprocessor"]
    forest_classifier = best_forest.named_steps["classifier"]
    forest_feature_names = forest_preprocessor.get_feature_names_out()
    importance_df = pd.DataFrame({
        "feature": forest_feature_names,
        "importance": forest_classifier.feature_importances_
    }).sort_values("importance", ascending=False)
    top_five_importance = importance_df.head(5).copy()
    top_five_importance.to_csv(
        OUTPUT_DIR / "random_forest_top5_importance.csv", index=False
    )
    print("\nTop five Random Forest features:")
    print(top_five_importance.to_string(index=False))

    # Logistic Regression signs for three business-relevant features.
    best_logistic = logistic_grid.best_estimator_
    logistic_preprocessor = best_logistic.named_steps["preprocessor"]
    logistic_classifier = best_logistic.named_steps["classifier"]
    logistic_feature_names = logistic_preprocessor.get_feature_names_out()
    coefficient_df = pd.DataFrame({
        "feature": logistic_feature_names,
        "coefficient": logistic_classifier.coef_[0]
    })
    business_readings = {
        "support_calls_90d": {
            "positive": "More recent support calls are associated with higher predicted churn risk.",
            "negative": "More recent support calls are associated with lower predicted churn risk."
        },
        "tenure_months": {
            "positive": "Longer customer tenure is associated with higher predicted churn risk.",
            "negative": "Longer customer tenure is associated with lower predicted churn risk."
        },
        "n_failed_6m": {
            "positive": "More failed recharge attempts are associated with higher predicted churn risk.",
            "negative": "More failed recharge attempts are associated with lower predicted churn risk."
        }
    }
    coefficient_rows = []
    for raw_feature, reading_options in business_readings.items():
        matches = coefficient_df[
            coefficient_df["feature"].astype(str).str.endswith("__" + raw_feature)
        ]
        if matches.empty:
            matches = coefficient_df[coefficient_df["feature"] == raw_feature]
        if matches.empty:
            raise ValueError(f"Could not find coefficient for {raw_feature}")
        row = matches.iloc[0]
        value = float(row["coefficient"])
        sign = "positive" if value > 0 else "negative" if value < 0 else "zero"
        reading = reading_options.get(sign, "The fitted coefficient is zero, so this feature has no linear directional effect in this model.")
        coefficient_rows.append({
            "feature": str(row["feature"]),
            "coefficient": value,
            "sign": sign,
            "business_reading": reading
        })
    selected_coefficients_df = pd.DataFrame(coefficient_rows)
    selected_coefficients_df.to_csv(
        OUTPUT_DIR / "logistic_regression_key_coefficients.csv", index=False
    )
    print("\nLogistic Regression coefficient signs:")
    print(selected_coefficients_df.to_string(index=False))

    # Use the model and threshold already selected from validation cost.
    selected_model_name = str(selected_model_decision.iloc[0]["selected_model"])
    selected_threshold = float(selected_model_decision.iloc[0]["selected_threshold"])
    model_lookup = {
        "Logistic Regression": logistic_grid.best_estimator_,
        "Random Forest": forest_grid.best_estimator_
    }
    if selected_model_name not in model_lookup:
        raise ValueError(f"Unexpected selected model: {selected_model_name}")
    selected_pipeline = model_lookup[selected_model_name]

    # Persist the fitted pipeline. Threshold is retained in selected_model_decision.csv.
    model_path = OUTPUT_DIR / "churn_model.joblib"
    joblib.dump(selected_pipeline, model_path)

    # Verify exact prediction reproduction after reloading. This does not
    # alter model choice or the already-frozen validation threshold.
    original_probabilities = selected_pipeline.predict_proba(X_test)[:, 1]
    original_predictions = (original_probabilities >= selected_threshold).astype(int)
    reloaded_pipeline = joblib.load(model_path)
    reloaded_probabilities = reloaded_pipeline.predict_proba(X_test)[:, 1]
    reloaded_predictions = (reloaded_probabilities >= selected_threshold).astype(int)
    predictions_identical = bool(np.array_equal(original_predictions, reloaded_predictions))
    probabilities_identical = bool(np.array_equal(original_probabilities, reloaded_probabilities))
    assert predictions_identical, "Reloaded pipeline did not reproduce test predictions exactly."
    print("\nSaved fitted pipeline:", model_path)
    print("Reloaded test predictions identical:", predictions_identical)
    print("Reloaded probabilities identical:", probabilities_identical)

    # One score row per test subscriber; churned is the observed test label.
    test_scores = pd.DataFrame({
        "subscriber_id": modelling.loc[X_test.index, "subscriber_id"].to_numpy(),
        "churn_probability": original_probabilities,
        "churned": np.asarray(y_test, dtype=int)
    })
    assert len(test_scores) == 480, f"Expected 480 test rows, got {len(test_scores)}"
    assert test_scores["subscriber_id"].is_unique
    test_scores.to_csv(OUTPUT_DIR / "test_scores.csv", index=False)
    print("Saved test scores:", OUTPUT_DIR / "test_scores.csv")
    print("Test score rows:", len(test_scores))

    # Add/update the Part B explanation in README, before Part C if present.
    readme_path = BASE_DIR / "README.md"
    start_marker = "<!-- BEGIN PART B MODEL EXPLAIN-PERSIST-SCORE -->"
    end_marker = "<!-- END PART B MODEL EXPLAIN-PERSIST-SCORE -->"
    importance_lines = "\n".join(
        f"| `{row.feature}` | {row.importance:.4f} |"
        for row in top_five_importance.itertuples(index=False)
    )
    coefficient_lines = "\n".join(
        f"| `{row.feature}` | {row.coefficient:+.4f} | {row.business_reading} |"
        for row in selected_coefficients_df.itertuples(index=False)
    )
    readme_block = (
        start_marker + "\n\n"
        + "### Explainability, Model Persistence and Test Scores\n\n"
        + f"**Selected model:** {selected_model_name}  \n"
        + f"**Validation-selected alert threshold:** {selected_threshold:.2f}\n\n"
        + "#### Five most important Random Forest features\n\n"
        + "| Pipeline feature name | Importance |\n|---|---:|\n"
        + importance_lines + "\n\n"
        + "#### Logistic Regression coefficient signs\n\n"
        + "| Pipeline feature name | Coefficient | Business interpretation |\n|---|---:|---|\n"
        + coefficient_lines + "\n\n"
        + "#### Model persistence and prediction verification\n\n"
        + "The selected fitted pipeline was saved to `outputs/churn_model.joblib` and reloaded with `joblib.load`. "
        + f"The reloaded pipeline reproduced the original test-set binary predictions exactly using the validation-selected threshold ({str(predictions_identical).lower()}). "
        + "The threshold is recorded in `outputs/selected_model_decision.csv`.\n\n"
        + "`outputs/test_scores.csv` contains one row for each of the 480 test subscribers, with `subscriber_id`, `churn_probability`, and the actual outcome `churned`.\n\n"
        + "#### Data-split and leakage controls\n\n"
        + "The data was split in this order: (1) 20% was set aside as the stratified test set; (2) the remaining 80% was split into training (75% of that development set) and validation (25%); (3) imputers, scaler and encoder were fitted only within training-data pipelines; (4) cross-validation and hyperparameter tuning used training rows only; (5) the alert threshold was selected using validation costs only; and (6) the held-out test set was used only for final evaluation and prediction-reproduction verification. **No imputer, scaler or encoder was fitted using test rows, and no threshold search used test rows.**\n\n"
        + end_marker
    )

    existing_readme = readme_path.read_text(encoding="utf-8") if readme_path.exists() else "# TataPlay Churn Prediction\n"
    if start_marker in existing_readme and end_marker in existing_readme:
        before, remainder = existing_readme.split(start_marker, 1)
        _, after = remainder.split(end_marker, 1)
        existing_readme = before.rstrip() + "\n\n" + after.lstrip()

    part_c_match = re.search(r"(?im)^#{1,6}\s+Part C\b.*$", existing_readme)
    if part_c_match:
        updated_readme = (
            existing_readme[:part_c_match.start()].rstrip() + "\n\n"
            + readme_block + "\n\n"
            + existing_readme[part_c_match.start():].lstrip()
        )
    else:
        updated_readme = existing_readme.rstrip() + "\n\n" + readme_block + "\n"
    readme_path.write_text(updated_readme, encoding="utf-8")
    print("Updated README:", readme_path)

    return top_five_importance, selected_coefficients_df, test_scores


# =====================================================
# 14. MAIN EXECUTION
# =====================================================

if __name__ == "__main__":

    subscribers, recharges = load_data()

    recharge_features = create_recharge_features(recharges)

    modelling = build_modelling_table(
        subscribers,
        recharge_features
    )

    validate_modelling_table(modelling)

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test
    ) = split_data(modelling)

    (
        preprocessor,
        X_train_transformed,
        X_validation_transformed,
        X_test_transformed
    ) = preprocess_and_validate(
        X_train,
        X_validation,
        X_test,
        modelling
    )

    results = run_leakage_experiment(
        modelling,
        X_train,
        X_validation,
        y_train,
        y_validation
    )

    print("\n--- LEAKAGE EXPERIMENT RESULTS ---")
    print(results.to_string(index=False))

    model_results, depth_results = run_baseline_and_overfitting_experiments(
        preprocessor,
        X_train,
        X_validation,
        y_train,
        y_validation
    )

    logistic_grid, forest_grid, cv_summary = run_cross_validation_tuning(
        preprocessor,
        X_train,
        y_train
    )

    print("\n--- CROSS-VALIDATION TUNING SUMMARY ---")
    print(cv_summary.to_string(index=False))

    (
        validation_cost_curve,
        validation_threshold_selection,
        test_cost_results,
        selected_model_decision
    ) = run_cost_threshold_evaluation(
        logistic_grid,
        forest_grid,
        X_validation,
        y_validation,
        X_test,
        y_test
    )

    (
        top_five_importance,
        logistic_key_coefficients,
        test_scores
    ) = explain_persist_and_score(
        logistic_grid,
        forest_grid,
        selected_model_decision,
        modelling,
        X_test,
        y_test
    )

    print("\nAll modelling table, preprocessing, leakage, baseline, overfitting, CV tuning, cost evaluation, explainability, persistence and scoring tasks completed!")
