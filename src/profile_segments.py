"""
Part C - Task 1 and Task 2: K-means metrics, segment profiling and assignment.

Run from the TataPlay project root:
    python src/profile_segments.py

Reads:
    data/clean/subscribers.csv

Writes:
    outputs/kmeans_metrics.csv
    outputs/kmeans_elbow.png
    outputs/segment_profile.csv
    outputs/segments.csv
    outputs/new_subscriber_assignment.csv

The churn label is used ONLY for segment profiling and naming. It is never
included in the clustering features or K-means fit.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
K_VALUES = range(2, 9)
CHOSEN_K = 4
RANDOM_STATE = 42

NEW_SUBSCRIBER = pd.DataFrame(
    [{
        "tenure_months": 4,
        "hours_watched_per_week": 15,
        "monthly_recharge_inr": 520,
    }]
)


def assign_business_names(profile):
    """Give every cluster a distinct, data-driven business name."""
    names = {}

    premium_id = int(profile["mean_monthly_recharge_inr"].idxmax())
    at_risk_id = int(profile["churn_rate"].idxmax())

    names[premium_id] = "Premium"

    if at_risk_id == premium_id:
        raise ValueError(
            "The highest-recharge and highest-churn segments are the same. "
            "Review the profile before assigning the required labels."
        )
    names[at_risk_id] = "At-Risk"

    remaining = [
        int(i) for i in profile.index
        if int(i) not in {premium_id, at_risk_id}
    ]

    # Name the remaining segments by viewing behaviour and tenure.
    for segment_id in remaining:
        row = profile.loc[segment_id]
        if row["mean_hours_per_week"] >= profile["mean_hours_per_week"].median():
            candidate = "Engaged Viewers"
        elif row["mean_tenure_months"] >= profile["mean_tenure_months"].median():
            candidate = "Established Subscribers"
        else:
            candidate = "Casual Subscribers"

        # Keep names unique if two remaining clusters meet the same rule.
        if candidate in names.values():
            candidate = (
                "Established Subscribers"
                if candidate == "Engaged Viewers"
                else "Engaged Viewers"
            )
        names[segment_id] = candidate

    return names


def recommended_action(name):
    actions = {
        "Premium": (
            "Protect value with loyalty benefits, premium content previews "
            "and personalised upgrade or add-on offers."
        ),
        "At-Risk": (
            "Prioritise proactive retention outreach; investigate service "
            "issues and offer a relevant save offer before renewal."
        ),
        "Engaged Viewers": (
            "Encourage auto-renewal and cross-sell relevant content packs "
            "based on viewing preferences."
        ),
        "Established Subscribers": (
            "Reward tenure with a loyalty offer and promote content suited "
            "to their established viewing habits."
        ),
        "Casual Subscribers": (
            "Use low-cost, personalised recommendations and a limited-time "
            "engagement offer to increase viewing."
        ),
    }
    return actions.get(
        name,
        "Use a targeted, low-cost campaign based on the segment's profile."
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Run Part A first and check the path."
        )

    df = pd.read_csv(INPUT_FILE)

    required = ["subscriber_id", "churned", *FEATURES]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in clean subscribers: {missing}")
    if len(df) != 2400:
        raise ValueError(f"Expected 2,400 clean subscribers; found {len(df)}.")
    if df["subscriber_id"].duplicated().any():
        raise ValueError("subscriber_id is not unique in the clean subscriber file.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError(
            "Clustering columns contain missing or non-numeric values. "
            "Resolve these in Part A rather than silently dropping subscribers."
        )

    churn = pd.to_numeric(df["churned"], errors="coerce")
    if churn.isna().any() or not set(churn.unique()).issubset({0, 1}):
        raise ValueError("churned must contain only 0 and 1 for profiling.")

    # Scale only the three approved clustering variables.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Calculate K=2...8 metrics for the elbow/silhouette report.
    metric_rows = []
    for k in K_VALUES:
        candidate = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )
        candidate_labels = candidate.fit_predict(X_scaled)
        metric_rows.append({
            "k": k,
            "inertia": candidate.inertia_,
            "silhouette_score": silhouette_score(X_scaled, candidate_labels),
        })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "kmeans_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(metrics["k"], metrics["inertia"], marker="o")
    ax.set(title="K-means Elbow: Subscriber Segmentation",
           xlabel="Number of clusters (K)", ylabel="Inertia")
    ax.set_xticks(list(K_VALUES))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "kmeans_elbow.png", dpi=150)
    plt.close(fig)

    # Fit the selected K=4 model. The churn label is deliberately absent.
    kmeans = KMeans(
        n_clusters=CHOSEN_K,
        n_init=10,
        random_state=RANDOM_STATE,
    )
    labels = kmeans.fit_predict(X_scaled)

    profiled = df[["subscriber_id"]].copy()
    profiled["segment_id"] = labels
    profiled["churned_for_profile_only"] = churn.astype(int).to_numpy()

    # Profile means and churn rate after clustering is complete.
    work = profiled.join(X.reset_index(drop=True))
    profile = (
        work.groupby("segment_id")
        .agg(
            segment_size=("subscriber_id", "size"),
            mean_tenure_months=("tenure_months", "mean"),
            mean_hours_per_week=("hours_watched_per_week", "mean"),
            mean_monthly_recharge_inr=("monthly_recharge_inr", "mean"),
            churn_rate=("churned_for_profile_only", "mean"),
        )
        .sort_index()
    )
    profile["churn_rate"] = profile["churn_rate"] * 100

    names = assign_business_names(profile)
    profile["segment_name"] = [names[int(i)] for i in profile.index]
    profile["recommended_action"] = profile["segment_name"].map(recommended_action)

    # Keep the business labels on the profile table for easy review.
    profile.reset_index().to_csv(
        OUTPUT_DIR / "segment_profile.csv", index=False
    )

    # Required Part C file: one row for each of the 2,400 subscribers.
    segment_output = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "segment_id": labels,
        "segment_name": [names[int(i)] for i in labels],
    })
    segment_output.to_csv(OUTPUT_DIR / "segments.csv", index=False)

    # Manual nearest-centroid calculation for the new subscriber.
    new_scaled = scaler.transform(NEW_SUBSCRIBER[FEATURES])
    distances = np.linalg.norm(
        kmeans.cluster_centers_ - new_scaled[0],
        axis=1,
    )
    nearest_order = np.argsort(distances)
    manual_nearest_id = int(nearest_order[0])
    predicted_id = int(kmeans.predict(new_scaled)[0])

    if manual_nearest_id != predicted_id:
        raise AssertionError(
            "Manual nearest-centroid assignment does not match kmeans.predict."
        )

    distance_rows = []
    for segment_id in range(CHOSEN_K):
        distance_rows.append({
            "segment_id": segment_id,
            "segment_name": names[segment_id],
            "euclidean_distance": float(distances[segment_id]),
            "nearest": segment_id == manual_nearest_id,
        })
    distance_table = pd.DataFrame(distance_rows).sort_values(
        "euclidean_distance"
    )
    distance_table.to_csv(
        OUTPUT_DIR / "new_subscriber_assignment.csv", index=False
    )

    print("\nK-means metrics:")
    print(metrics.to_string(index=False, formatters={
        "inertia": "{:.1f}".format,
        "silhouette_score": "{:.3f}".format,
    }))

    print(f"\nSegment profile for K={CHOSEN_K}:")
    print(profile.reset_index().to_string(index=False, formatters={
        "mean_tenure_months": "{:.1f}".format,
        "mean_hours_per_week": "{:.1f}".format,
        "mean_monthly_recharge_inr": "{:.2f}".format,
        "churn_rate": "{:.1f}%".format,
    }))

    print("\nNew subscriber: tenure=4, weekly hours=15, recharge=INR 520")
    print("Distances to centroids (nearest first):")
    print(distance_table.to_string(index=False, formatters={
        "euclidean_distance": "{:.4f}".format,
    }))
    print(
        f"\nManual nearest centroid: segment {manual_nearest_id} "
        f"({names[manual_nearest_id]})"
    )
    print(f"kmeans.predict result: segment {predicted_id} ({names[predicted_id]})")
    print("Agreement check: PASSED")

    print("\nFiles saved:")
    for filename in [
        "kmeans_metrics.csv",
        "kmeans_elbow.png",
        "segment_profile.csv",
        "segments.csv",
        "new_subscriber_assignment.csv",
    ]:
        print(f"  outputs/{filename}")


if __name__ == "__main__":
    main()
