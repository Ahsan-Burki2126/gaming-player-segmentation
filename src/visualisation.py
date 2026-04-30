"""
=============================================================================
FILE: visualisation.py
PURPOSE: All EDA (Exploratory Data Analysis) and cluster visualisation charts.

CHARTS GENERATED:
  EDA:
    1. Feature distributions (histograms for all numeric columns)
    2. Correlation heatmap
    3. Pair plot (scatter matrix of key features)
    4. Box plots by true archetype
    5. Missing values bar chart

  CLUSTERING:
    6.  PCA 2D scatter — coloured by cluster
    7.  PCA 3D scatter — interactive-style
    8.  Cluster size bar chart
    9.  Radar chart — cluster personality profiles
    10. Feature box plots by cluster
=============================================================================
"""

# --- Standard library --------------------------------------------------------
import os
import warnings

# --- Third-party -------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 — enables 3D axes

# --- Internal ----------------------------------------------------------------
from config import OUTPUTS_DIR, CLUSTER_NAMES

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

# Consistent colour palette — one colour per cluster
CLUSTER_COLORS = ["#7F77DD", "#1D9E75", "#D85A30", "#D4537E", "#378ADD",
                  "#639922", "#BA7517", "#888780"]


# =============================================================================
# EDA VISUALISATIONS
# =============================================================================

def plot_feature_distributions(df: pd.DataFrame, feature_cols: list):
    """
    Plot a histogram for each numeric feature to understand distributions.

    Histograms show:
      - Whether data is normally distributed, skewed, or bimodal
      - The range and typical values of each feature
      - Presence of outliers (long tails)

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list of numeric column names to plot
    """
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Calculate grid dimensions for subplots
    n = len(feature_cols)
    ncols = 4                          # 4 charts per row
    nrows = (n + ncols - 1) // ncols   # Ceiling division for number of rows

    fig, axes = plt.subplots(nrows, ncols, figsize=(20, nrows * 3.5))
    # axes.flatten() converts 2D array of axes into a 1D list for easy iteration
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        # bins=40: number of histogram bars
        # kde=True: overlay a smooth kernel density estimate curve
        # color: use our purple palette colour
        sns.histplot(df[col].dropna(), bins=40, kde=True,
                     color=CLUSTER_COLORS[0], ax=ax, alpha=0.7)

        ax.set_title(col.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Count", fontsize=8)

    # Hide any unused subplot panels
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "feature_distributions.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✓ Feature distributions saved: {path}")


def plot_correlation_heatmap(df: pd.DataFrame, feature_cols: list):
    """
    Plot a correlation heatmap for all numeric features.

    The correlation matrix shows how strongly features are linearly related.
    Values close to +1 = strong positive correlation (both go up together)
    Values close to -1 = strong negative correlation (one up, one down)
    Values close to 0  = no linear relationship

    High correlations between features can cause redundancy in K-Means
    (both features say the same thing). PCA helps handle this.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list of columns to correlate
    """
    # .corr() computes the Pearson correlation coefficient between all column pairs
    corr_matrix = df[feature_cols].corr()

    fig, ax = plt.subplots(figsize=(16, 14))

    # mask=np.triu(...): hide the upper triangle to avoid duplicate information
    # annot=True: print correlation values inside each cell
    # fmt=".1f": format to 1 decimal place
    # cmap="coolwarm": blue=negative, white=zero, red=positive correlation
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".1f",
                cmap="coolwarm", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.3, ax=ax,
                cbar_kws={"label": "Pearson Correlation"})

    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "correlation_heatmap.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✓ Correlation heatmap saved: {path}")


def plot_missing_values(df_raw: pd.DataFrame):
    """
    Bar chart showing the count of missing values per column.
    Useful for understanding data quality before cleaning.
    """
    missing = df_raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if missing.empty:
        print("No missing values found.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    missing.plot(kind="bar", ax=ax, color=CLUSTER_COLORS[2], edgecolor="white")
    ax.set_title("Missing Values Per Column", fontsize=13, fontweight="bold")
    ax.set_xlabel("Column", fontsize=11)
    ax.set_ylabel("Missing Count", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "missing_values.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✓ Missing values chart saved: {path}")


# =============================================================================
# CLUSTER VISUALISATIONS
# =============================================================================

def plot_pca_2d(X_pca_2d: np.ndarray, labels: np.ndarray,
                title: str = "K-Means Clusters — PCA 2D"):
    """
    Scatter plot of all players projected to 2D via PCA, coloured by cluster.

    Each dot = one player.
    Position = where they sit in the 2D PCA space.
    Colour = which cluster they were assigned to.

    Well-separated colour groups = K-Means found distinct, meaningful clusters.

    Parameters
    ----------
    X_pca_2d : np.ndarray of shape (n, 2)
        PCA-reduced coordinates for each player.
    labels : np.ndarray of shape (n,)
        Cluster label for each player.
    title : str
        Chart title.
    """
    fig, ax = plt.subplots(figsize=(12, 8))

    unique_labels = sorted(np.unique(labels))

    for label in unique_labels:
        # Boolean mask: True for all points in this cluster
        mask = labels == label
        cluster_name = CLUSTER_NAMES.get(label, f"Cluster {label}")
        color = CLUSTER_COLORS[label % len(CLUSTER_COLORS)]

        # Plot points for this cluster
        ax.scatter(
            X_pca_2d[mask, 0],   # PC1 coordinates
            X_pca_2d[mask, 1],   # PC2 coordinates
            c=color,
            label=cluster_name,
            alpha=0.5,           # Semi-transparent to show overlaps
            s=15,                # Point size
            linewidths=0
        )

    ax.set_xlabel("Principal Component 1", fontsize=12)
    ax.set_ylabel("Principal Component 2", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="best", markerscale=2, fontsize=9)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "pca_2d_clusters.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ PCA 2D cluster plot saved: {path}")


def plot_pca_3d(X_pca_3d: np.ndarray, labels: np.ndarray):
    """
    3D scatter plot of clusters using 3-component PCA.

    Adds one more dimension of separation that the 2D plot can't show.
    """
    fig = plt.figure(figsize=(12, 9))
    # projection="3d" creates a 3D subplot
    ax = fig.add_subplot(111, projection="3d")

    for label in sorted(np.unique(labels)):
        mask = labels == label
        color = CLUSTER_COLORS[label % len(CLUSTER_COLORS)]
        name = CLUSTER_NAMES.get(label, f"Cluster {label}")

        ax.scatter(
            X_pca_3d[mask, 0],   # PC1
            X_pca_3d[mask, 1],   # PC2
            X_pca_3d[mask, 2],   # PC3
            c=color, label=name,
            alpha=0.4, s=10
        )

    ax.set_xlabel("PC1", fontsize=10)
    ax.set_ylabel("PC2", fontsize=10)
    ax.set_zlabel("PC3", fontsize=10)
    ax.set_title("K-Means Clusters — PCA 3D", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", markerscale=2, fontsize=8)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "pca_3d_clusters.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"✓ PCA 3D cluster plot saved: {path}")


def plot_cluster_sizes(labels: np.ndarray):
    """
    Horizontal bar chart showing how many players are in each cluster.

    Unbalanced clusters (one cluster has 80% of players) can indicate
    that K is too low or too high for the data.
    """
    # np.unique with return_counts returns (unique_values, counts)
    unique, counts = np.unique(labels, return_counts=True)
    names = [CLUSTER_NAMES.get(u, f"Cluster {u}") for u in unique]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [CLUSTER_COLORS[u % len(CLUSTER_COLORS)] for u in unique]

    bars = ax.barh(names, counts, color=colors, edgecolor="white", height=0.6)

    # Add count labels at the end of each bar
    for bar, count in zip(bars, counts):
        pct = count / counts.sum() * 100
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
                f"{count:,} ({pct:.1f}%)",
                va="center", ha="left", fontsize=10)

    ax.set_xlabel("Number of Players", fontsize=11)
    ax.set_title("Cluster Size Distribution", fontsize=13, fontweight="bold")
    ax.set_xlim(0, max(counts) * 1.25)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "cluster_sizes.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Cluster sizes chart saved: {path}")


def plot_radar_chart(profiles: pd.DataFrame):
    """
    Radar (spider) chart showing each cluster's normalised feature profile.

    Each "spoke" of the radar represents one feature.
    A cluster that extends far out on a spoke has high values for that feature.
    Comparing the shapes lets you see personality differences at a glance.
    """
    # Select the most interpretable features for the radar
    radar_features = [
        "kill_death_ratio", "win_rate", "purchase_count",
        "team_play_score", "total_playtime_hours",
        "days_since_last_login", "friend_count", "level"
    ]
    # Only use features that exist in the profiles DataFrame
    radar_features = [f for f in radar_features if f in profiles.columns]

    # Normalise each feature to 0–1 range
    radar_data = profiles[radar_features].copy()
    radar_data = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min() + 1e-9)

    # Number of features = number of spokes on the radar
    N = len(radar_features)

    # Compute the angle for each spoke (evenly spaced around 360°)
    # np.linspace(0, 2π, N+1)[:-1] gives N evenly spaced angles
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    # Close the radar shape by repeating the first angle at the end
    angles += angles[:1]

    fig, axes = plt.subplots(1, len(radar_data),
                             figsize=(5 * len(radar_data), 5),
                             subplot_kw=dict(polar=True))  # polar=True makes it circular

    if len(radar_data) == 1:
        axes = [axes]  # Ensure axes is always a list

    for idx, (cluster_id, row) in enumerate(radar_data.iterrows()):
        ax = axes[idx]
        values = row.tolist() + row.tolist()[:1]   # Close the polygon
        color = CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]
        name = CLUSTER_NAMES.get(cluster_id, f"Cluster {cluster_id}")

        # Draw the filled polygon
        ax.fill(angles, values, color=color, alpha=0.25)
        # Draw the outline
        ax.plot(angles, values, color=color, linewidth=2)

        # Add feature labels at each spoke tip
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([f.replace("_", "\n") for f in radar_features],
                           fontsize=7)

        # Set radial grid from 0 to 1
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.50, 0.75])
        ax.set_yticklabels(["0.25", "0.50", "0.75"], fontsize=6, color="grey")

        ax.set_title(name, fontsize=10, fontweight="bold", pad=15, color=color)

    fig.suptitle("Cluster Radar Profiles", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "cluster_radar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✓ Radar chart saved: {path}")


def plot_feature_boxplots(df_labeled: pd.DataFrame, feature_cols: list):
    """
    Box plots of key features split by cluster.

    Box plots show the distribution within each cluster for each feature.
    The box spans Q1 to Q3 (the middle 50% of values).
    The line inside the box is the median.
    Whiskers extend to 1.5×IQR beyond the box.
    Dots beyond whiskers are outliers.

    If clusters are well-separated, boxes for different clusters should
    have minimal overlap on important features.
    """
    key_features = [
        "kill_death_ratio", "win_rate", "purchase_count",
        "days_since_last_login", "total_playtime_hours", "team_play_score",
        "level", "engagement_score"
    ]
    key_features = [f for f in key_features if f in df_labeled.columns]

    ncols = 2
    nrows = (len(key_features) + 1) // 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, nrows * 4))
    axes = axes.flatten()

    # Create a mapping from cluster id to name for the x-axis labels
    df_labeled["Cluster"] = df_labeled["cluster"].map(CLUSTER_NAMES)

    for i, feat in enumerate(key_features):
        ax = axes[i]
        # hue="Cluster": colour each cluster differently
        # palette: our custom colour list
        palette = {name: CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
                   for cid, name in CLUSTER_NAMES.items()}

        sns.boxplot(data=df_labeled, x="Cluster", y=feat,
                    palette=palette, ax=ax, order=list(CLUSTER_NAMES.values()),
                    fliersize=2, linewidth=0.8)

        ax.set_title(feat.replace("_", " ").title(), fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("")

    # Hide unused panels
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions by Cluster", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(OUTPUTS_DIR, "feature_boxplots_by_cluster.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"✓ Feature box plots saved: {path}")


def run_all_visualisations(df_raw: pd.DataFrame,
                            df_labeled: pd.DataFrame,
                            X_pca_2d: np.ndarray,
                            X_pca_3d: np.ndarray,
                            labels: np.ndarray,
                            profiles: pd.DataFrame,
                            feature_cols: list):
    """
    Run all EDA and cluster visualisations in one call.
    """
    print("\n" + "=" * 60)
    print("GENERATING VISUALISATIONS")
    print("=" * 60)

    # For raw EDA plots, only use columns that exist in df_raw
    # (engineered features like engagement_score are only in df_labeled)
    raw_feature_cols = [c for c in feature_cols if c in df_raw.columns]

    # EDA charts
    plot_missing_values(df_raw)
    plot_feature_distributions(df_raw, raw_feature_cols)
    plot_correlation_heatmap(df_raw, raw_feature_cols)

    # Cluster charts
    plot_pca_2d(X_pca_2d, labels)
    plot_pca_3d(X_pca_3d, labels)
    plot_cluster_sizes(labels)
    plot_radar_chart(profiles)
    plot_feature_boxplots(df_labeled, feature_cols)

    print(f"\n✓ All charts saved to: {OUTPUTS_DIR}")
