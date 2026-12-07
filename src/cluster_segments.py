"""
Part C - Task 1: K-means clustering metrics.

Run from the TataPlay project root:
    python src/cluster_segments.py

Reads:
    data/clean/subscribers.csv

Writes:
    outputs/kmeans_metrics.csv
    outputs/kmeans_elbow.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent
SUBSCRIBERS_FILE = BASE_DIR / "data" / "clean" / "subscribers.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

CLUSTER_FEATURES = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr",
]
K_VALUES = range(2, 9)
RANDOM_STATE = 42


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not SUBSCRIBERS_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {SUBSCRIBERS_FILE}. "
            "Run the Part A cleaning script first."
        )

    subscribers = pd.read_csv(SUBSCRIBERS_FILE)

    required = CLUSTER_FEATURES
    missing_columns = [c for c in required if c not in subscribers.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if len(subscribers) != 2400:
        raise ValueError(
            f"Expected 2,400 clean subscribers, found {len(subscribers)}."
        )

    # Convert the three clustering variables to numeric and reject missing data.
    X = subscribers[CLUSTER_FEATURES].apply(pd.to_numeric, errors="coerce")
    missing_counts = X.isna().sum()
    if missing_counts.any():
        raise ValueError(
            "Clustering features contain missing/non-numeric values:\n"
            f"{missing_counts[missing_counts > 0].to_string()}\n"
            "Resolve these in Part A or document the required handling; "
            "do not silently drop subscribers."
        )

    # Standardise all 2,400 subscribers using only the three specified variables.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rows = []
    for k in K_VALUES:
        kmeans = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=RANDOM_STATE,
        )
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)

        rows.append(
            {
                "k": k,
                "inertia": float(kmeans.inertia_),
                "silhouette_score": float(score),
            }
        )

    results = pd.DataFrame(rows)
    output_csv = OUTPUT_DIR / "kmeans_metrics.csv"
    results.to_csv(output_csv, index=False)

    print("\nK-means results (all 2,400 subscribers; standardised features):")
    print(results.to_string(index=False, formatters={
        "inertia": "{:.1f}".format,
        "silhouette_score": "{:.3f}".format,
    }))
    print(f"\nSaved: {output_csv}")

    # Save an elbow plot to support the written interpretation.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results["k"], results["inertia"], marker="o")
    ax.set_title("K-means Elbow: Subscriber Segmentation")
    ax.set_xlabel("Number of clusters (K)")
    ax.set_ylabel("Inertia")
    ax.set_xticks(list(K_VALUES))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output_plot = OUTPUT_DIR / "kmeans_elbow.png"
    fig.savefig(output_plot, dpi=150)
    plt.close(fig)

    print(f"Saved: {output_plot}")
    print("\nSuggested final K for the next Part C tasks: 4.")
    print("Use the same fitted K=4 clustering setup for segment profiling "
          "and new-subscriber assignment.")


if __name__ == "__main__":
    main()
