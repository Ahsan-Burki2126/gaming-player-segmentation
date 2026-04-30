"""
=============================================================================
FILE: clustering.py
PURPOSE: Trains the K-Means model, selects optimal K, and evaluates clusters.

WHAT THIS FILE DOES:
  1. Elbow method     → plots inertia vs K to find the "bend"
  2. Silhouette analysis → scores how well-separated clusters are
  3. Train final model  → fits K-Means with the chosen optimal K
  4. Evaluate clusters  → silhouette, Davies-Bouldin, Calinski-Harabasz scores
  5. Profile clusters   → computes mean of each feature per cluster
  6. Save model         → serialises trained KMeans to disk

EVALUATION METRICS EXPLAINED:
  ┌─────────────────────────────────────────────────────────────────┐
  │ Silhouette Score  (higher is better, range: -1 to 1)           │
  │   Measures how similar a point is to its own cluster vs        │
  │   neighbouring clusters. Above 0.5 = good separation.         │
  ├─────────────────────────────────────────────────────────────────┤
  │ Davies-Bouldin Index  (lower is better, range: 0 to ∞)        │
  │   Ratio of within-cluster scatter to between-cluster distance. │
  │   0 = perfect separation. Typical good values: 0.5–1.5.       │
  ├─────────────────────────────────────────────────────────────────┤
  │ Calinski-Harabasz Index  (higher is better, range: 0 to ∞)    │
  │   Ratio of between-cluster dispersion to within-cluster.       │
  │   Sometimes called "Variance Ratio Criterion".                 │
  └─────────────────────────────────────────────────────────────────┘
=============================================================================
"""

# --- Standard library --------------------------------------------------------
import os
import warnings

# --- Third-party -------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend (no display required)
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,          # Overall average silhouette score
    silhouette_samples,        # Per-point silhouette scores
    davies_bouldin_score,      # Davies-Bouldin Index
    calinski_harabasz_score,   # Calinski-Harabasz Index
)
import joblib

# --- Internal ----------------------------------------------------------------
from config import (
    MODELS_DIR, OUTPUTS_DIR,
    K_MIN, K_MAX, OPTIMAL_K,
    N_INIT, MAX_ITER, RANDOM_SEED,
    CLUSTER_NAMES,
)

warnings.filterwarnings("ignore")

# Apply a clean visual style for all matplotlib charts
sns.set_theme(style="whitegrid", palette="muted")


# =============================================================================
# ELBOW METHOD
# =============================================================================

def run_elbow_method(X_scaled: np.ndarray) -> dict:
    """
    Run K-Means for K = K_MIN to K_MAX and record inertia for each K.

    The "elbow" is the point where adding more clusters gives diminishing
    returns in reducing inertia. That K is the optimal choice.

    Parameters
    ----------
    X_scaled : np.ndarray
        Standardised feature matrix of shape (n_players, n_features).

    Returns
    -------
    dict with keys "k_values" and "inertias"
    """
    print("\nRunning Elbow Method...")
    k_values = list(range(K_MIN, K_MAX))  # e.g. [2, 3, 4, ..., 11]
    inertias = []

    for k in k_values:
        # Train K-Means for this value of K
        km = KMeans(
            n_clusters=k,
            n_init=N_INIT,
            max_iter=MAX_ITER,
            random_state=RANDOM_SEED
        )
        km.fit(X_scaled)

        # .inertia_ = sum of squared distances from each point to its centroid
        inertias.append(km.inertia_)
        print(f"  K={k:2d}  Inertia={km.inertia_:,.0f}")

    # --- Plot ----------------------------------------------------------------
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(k_values, inertias, "o-", color="#7F77DD", linewidth=2.5,
            markersize=7, markerfacecolor="white", markeredgewidth=2)

    # Highlight the chosen optimal K with a vertical red dashed line
    ax.axvline(x=OPTIMAL_K, color="#D85A30", linestyle="--",
               linewidth=1.5, label=f"Chosen K={OPTIMAL_K}")

    ax.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax.set_ylabel("Inertia (Sum of Squared Distances)", fontsize=12)
    ax.set_title("Elbow Method — Finding Optimal K", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "elbow_plot.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Elbow plot saved: {path}")

    return {"k_values": k_values, "inertias": inertias}


# =============================================================================
# SILHOUETTE ANALYSIS
# =============================================================================

def run_silhouette_analysis(X_scaled: np.ndarray) -> dict:
    """
    Compute silhouette scores for each K and plot silhouette diagrams.

    HOW SILHOUETTE SCORE WORKS:
      For each point i:
        a(i) = mean distance from i to all OTHER points in its cluster
               (lower = tighter cluster)
        b(i) = mean distance from i to points in the NEAREST other cluster
               (higher = better separation)
        s(i) = (b(i) - a(i)) / max(a(i), b(i))
               → ranges from -1 (wrong cluster) to 1 (perfectly placed)

      The overall score is the mean of all s(i).

    Parameters
    ----------
    X_scaled : np.ndarray

    Returns
    -------
    dict mapping K → silhouette_score
    """
    print("\nRunning Silhouette Analysis...")
    scores = {}

    for k in range(K_MIN, K_MAX):
        km = KMeans(n_clusters=k, n_init=N_INIT,
                    max_iter=MAX_ITER, random_state=RANDOM_SEED)
        labels = km.fit_predict(X_scaled)

        # silhouette_score returns the MEAN silhouette across all points
        score = silhouette_score(X_scaled, labels)
        scores[k] = score
        print(f"  K={k:2d}  Silhouette Score={score:.4f}")

    # --- Summary plot --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(list(scores.keys()), list(scores.values()),
           color="#1D9E75", alpha=0.8, edgecolor="white")
    ax.axhline(y=0.5, color="#D85A30", linestyle="--",
               linewidth=1.5, label="Good threshold (0.5)")
    ax.axvline(x=OPTIMAL_K, color="#7F77DD", linestyle="--",
               linewidth=1.5, label=f"Chosen K={OPTIMAL_K}")
    ax.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax.set_ylabel("Mean Silhouette Score", fontsize=12)
    ax.set_title("Silhouette Score by K", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, "silhouette_scores.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Silhouette score plot saved: {path}")

    # --- Detailed silhouette plot for OPTIMAL_K ------------------------------
    # This shows per-cluster silhouette distributions (the "blade" plot)
    _plot_silhouette_diagram(X_scaled, OPTIMAL_K)

    return scores


def _plot_silhouette_diagram(X_scaled: np.ndarray, k: int):
    """
    Draw a silhouette diagram for a specific K value.

    Each cluster gets a "blade" — a horizontal bar showing per-point scores.
    Blades extending further right = better separation for that cluster.
    The red dashed line is the mean score.
    """
    km = KMeans(n_clusters=k, n_init=N_INIT,
                max_iter=MAX_ITER, random_state=RANDOM_SEED)
    labels = km.fit_predict(X_scaled)

    # Compute per-point silhouette values
    sample_silhouette_values = silhouette_samples(X_scaled, labels)
    avg_score = sample_silhouette_values.mean()

    fig, ax = plt.subplots(figsize=(10, 7))
    y_lower = 10  # Starting y position for first cluster blade

    colors = cm.nipy_spectral(np.linspace(0.2, 0.8, k))

    for i in range(k):
        # Get silhouette values for cluster i and sort them
        cluster_vals = np.sort(sample_silhouette_values[labels == i])
        size = len(cluster_vals)

        y_upper = y_lower + size  # Top y of this cluster's blade

        # Fill the blade with a colour
        ax.fill_betweenx(np.arange(y_lower, y_upper),
                         0, cluster_vals,
                         facecolor=colors[i], edgecolor=colors[i], alpha=0.8)

        # Label the cluster number in the middle of its blade
        ax.text(-0.05, y_lower + 0.5 * size, str(i), fontsize=9)
        y_lower = y_upper + 10  # Add gap between blades

    # Red dashed line at the mean silhouette score
    ax.axvline(x=avg_score, color="#D85A30", linestyle="--",
               linewidth=2, label=f"Mean = {avg_score:.3f}")

    ax.set_xlabel("Silhouette Coefficient", fontsize=12)
    ax.set_ylabel("Cluster", fontsize=12)
    ax.set_title(f"Silhouette Diagram — K={k}", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, f"silhouette_diagram_k{k}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Silhouette diagram saved: {path}")


# =============================================================================
# TRAIN FINAL MODEL
# =============================================================================

def train_final_model(X_scaled: np.ndarray) -> KMeans:
    """
    Train the final K-Means model using the chosen OPTIMAL_K.

    Parameters
    ----------
    X_scaled : np.ndarray

    Returns
    -------
    KMeans
        Fitted KMeans model object.
    """
    print(f"\nTraining final K-Means model (K={OPTIMAL_K})...")

    model = KMeans(
        n_clusters=OPTIMAL_K,    # Number of clusters from config
        n_init=N_INIT,           # 15 random initialisations, keep best
        max_iter=MAX_ITER,       # Up to 500 iterations to converge
        random_state=RANDOM_SEED,# Reproducible result
        algorithm="lloyd"        # Classic Lloyd's algorithm (default)
    )

    # fit_predict: trains the model AND returns cluster labels in one call
    labels = model.fit_predict(X_scaled)

    print(f"✓ Training complete")
    print(f"  Iterations until convergence: {model.n_iter_}")
    print(f"  Final inertia: {model.inertia_:,.0f}")

    # Show cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    for cluster, count in zip(unique, counts):
        pct = count / len(labels) * 100
        name = CLUSTER_NAMES.get(cluster, f"Cluster {cluster}")
        print(f"  Cluster {cluster} ({name}): {count:,} players ({pct:.1f}%)")

    # Save the trained model
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "kmeans_model.pkl")
    joblib.dump(model, model_path)
    print(f"✓ Model saved: {model_path}")

    return model


# =============================================================================
# EVALUATE CLUSTERS
# =============================================================================

def evaluate_clusters(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """
    Compute all cluster evaluation metrics and print a summary report.

    Parameters
    ----------
    X_scaled : np.ndarray
        Standardised feature matrix.
    labels : np.ndarray
        Cluster label for each player (output of model.predict).

    Returns
    -------
    dict with metric names and values.
    """
    print("\n" + "=" * 50)
    print("CLUSTER EVALUATION REPORT")
    print("=" * 50)

    # Silhouette Score: -1 to 1, higher is better
    sil = silhouette_score(X_scaled, labels)

    # Davies-Bouldin: 0 to ∞, lower is better
    db  = davies_bouldin_score(X_scaled, labels)

    # Calinski-Harabasz: 0 to ∞, higher is better
    ch  = calinski_harabasz_score(X_scaled, labels)

    print(f"  Silhouette Score    : {sil:.4f}  (higher=better, range -1 to 1)")
    print(f"  Davies-Bouldin Index: {db:.4f}  (lower=better, range 0 to ∞)")
    print(f"  Calinski-Harabasz  : {ch:.2f} (higher=better, range 0 to ∞)")
    print("=" * 50)

    return {
        "silhouette_score": sil,
        "davies_bouldin_index": db,
        "calinski_harabasz_index": ch,
    }


# =============================================================================
# CLUSTER PROFILING
# =============================================================================

def profile_clusters(df: pd.DataFrame,
                     labels: np.ndarray,
                     feature_cols: list) -> pd.DataFrame:
    """
    Compute the mean value of each feature per cluster and save as CSV.

    This is how you understand WHAT each cluster represents.
    A cluster with high kill_death_ratio + high win_rate + low purchase_count
    is clearly a competitive player, not a social one.

    Parameters
    ----------
    df : pd.DataFrame
        The processed player DataFrame.
    labels : np.ndarray
        Cluster label for each player.
    feature_cols : list
        Columns to include in the profile.

    Returns
    -------
    pd.DataFrame
        Profile table: rows = clusters, columns = features.
    """
    # Attach cluster labels to a copy of the DataFrame
    df_labeled = df.copy()
    df_labeled["cluster"] = labels
    df_labeled["cluster_name"] = df_labeled["cluster"].map(CLUSTER_NAMES)

    # Compute mean of each feature grouped by cluster label
    # numeric_only=True prevents errors on string columns
    profile = df_labeled.groupby("cluster")[feature_cols].mean().round(3)

    # Add cluster names as a column for readability
    profile["cluster_name"] = profile.index.map(CLUSTER_NAMES)

    print("\nCluster Profiles (feature means):")
    print(profile[["cluster_name"] + feature_cols[:6]].to_string())

    # Save profile to CSV
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    profile_path = os.path.join(OUTPUTS_DIR, "cluster_profiles.csv")
    profile.to_csv(profile_path)
    print(f"\n✓ Cluster profiles saved: {profile_path}")

    # --- Heatmap of cluster profiles -----------------------------------------
    fig, ax = plt.subplots(figsize=(18, 6))

    # Select the most informative features for the heatmap
    heatmap_cols = [
        "kill_death_ratio", "win_rate", "purchase_count",
        "days_since_last_login", "team_play_score", "total_playtime_hours",
        "engagement_score", "skill_composite", "social_index",
        "monetisation_rate", "churn_risk_score"
    ]
    # Only use columns that exist in profile
    heatmap_cols = [c for c in heatmap_cols if c in profile.columns]

    # Normalise each column to 0–1 for fair visual comparison
    hm_data = profile[heatmap_cols].copy()
    hm_data = (hm_data - hm_data.min()) / (hm_data.max() - hm_data.min() + 1e-9)

    # Set row labels to cluster names
    hm_data.index = [CLUSTER_NAMES.get(i, f"Cluster {i}") for i in hm_data.index]

    # sns.heatmap: coloured grid where darker = higher value
    sns.heatmap(hm_data, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Normalised Value"})

    ax.set_title("Cluster Feature Profiles (Normalised)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Features", fontsize=11)
    ax.set_ylabel("Cluster", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    heatmap_path = os.path.join(OUTPUTS_DIR, "cluster_heatmap.png")
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Cluster heatmap saved: {heatmap_path}")

    return df_labeled, profile


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def run_clustering_pipeline(X_scaled: np.ndarray,
                             X_pca_2d: np.ndarray,
                             df: pd.DataFrame,
                             feature_cols: list) -> dict:
    """
    Run the full clustering pipeline: elbow → silhouette → train → evaluate → profile.

    Parameters
    ----------
    X_scaled  : Standardised features
    X_pca_2d  : 2D PCA projection for scatter plotting
    df        : Processed player DataFrame
    feature_cols : Feature column names

    Returns
    -------
    dict with model, labels, metrics, profiles
    """
    print("\n" + "=" * 60)
    print("CLUSTERING PIPELINE")
    print("=" * 60)

    # Step 1: Elbow method
    elbow_results = run_elbow_method(X_scaled)

    # Step 2: Silhouette analysis
    sil_scores = run_silhouette_analysis(X_scaled)

    # Step 3: Train final model
    model = train_final_model(X_scaled)
    labels = model.labels_  # Cluster label for every player

    # Step 4: Evaluate
    metrics = evaluate_clusters(X_scaled, labels)

    # Step 5: Profile clusters
    df_labeled, profiles = profile_clusters(df, labels, feature_cols)

    return {
        "model": model,
        "labels": labels,
        "metrics": metrics,
        "df_labeled": df_labeled,
        "profiles": profiles,
        "elbow": elbow_results,
        "silhouette_scores": sil_scores,
    }


if __name__ == "__main__":
    # Standalone test — load preprocessed data and run clustering
    from preprocessing import run_preprocessing_pipeline

    result = run_preprocessing_pipeline()
    cluster_result = run_clustering_pipeline(
        result["X_scaled"],
        result["X_pca_2d"],
        result["df"],
        result["feature_cols"]
    )
    print("\nDone. Check the outputs/ folder for charts.")
