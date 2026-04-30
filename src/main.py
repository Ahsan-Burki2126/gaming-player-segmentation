"""
=============================================================================
FILE: src/main.py
PURPOSE: Master pipeline runner — executes every stage in the correct order.

RUN THIS FILE to go from zero to a fully trained, evaluated model:
  python src/main.py

STAGES EXECUTED:
  Stage 1 → Generate synthetic dataset        (data_generator.py)
  Stage 2 → Clean + preprocess + scale        (preprocessing.py)
  Stage 3 → Train K-Means + evaluate          (clustering.py)
  Stage 4 → Generate all charts               (visualisation.py)
  Stage 5 → Print final summary report

After this runs successfully:
  - data/raw_players.csv           → raw dataset
  - data/processed_players.csv     → cleaned + scaled dataset
  - models/kmeans_model.pkl        → trained K-Means model
  - models/scaler.pkl              → fitted StandardScaler
  - models/pca_2d.pkl              → fitted PCA (2D)
  - models/pca_3d.pkl              → fitted PCA (3D)
  - outputs/*.png                  → all EDA + cluster charts
  - outputs/cluster_profiles.csv   → cluster feature profiles
=============================================================================
"""

# --- Standard library --------------------------------------------------------
import os
import sys
import time

# --- Add src directory to Python path so imports work ----------------------
# When running as: python src/main.py
# Python's working directory is the project root, but relative imports
# still need the src/ folder on the path.
sys.path.append(os.path.dirname(__file__))

# --- Internal imports --------------------------------------------------------
from config import (
    DATA_DIR, MODELS_DIR, OUTPUTS_DIR,
    NUM_PLAYERS, OPTIMAL_K, FEATURE_COLUMNS,
)
from data_generator import generate_dataset, save_dataset
from preprocessing import run_preprocessing_pipeline
from clustering import run_clustering_pipeline
from visualisation import run_all_visualisations


def print_banner(title: str):
    """Print a formatted section banner to the console."""
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_summary(cluster_result: dict, preprocessing_result: dict):
    """
    Print a final human-readable summary of the entire pipeline run.

    Parameters
    ----------
    cluster_result : dict
        Output from run_clustering_pipeline()
    preprocessing_result : dict
        Output from run_preprocessing_pipeline()
    """
    print_banner("FINAL PIPELINE SUMMARY")

    metrics = cluster_result["metrics"]
    labels  = cluster_result["labels"]
    model   = cluster_result["model"]

    print(f"\n  Dataset")
    print(f"    Total players     : {len(labels):,}")
    print(f"    Feature dimensions: {preprocessing_result['X_scaled'].shape[1]}")

    print(f"\n  Model")
    print(f"    Algorithm         : K-Means (Lloyd's)")
    print(f"    Optimal K         : {OPTIMAL_K}")
    print(f"    Iterations run    : {model.n_iter_}")
    print(f"    Final inertia     : {model.inertia_:,.0f}")

    print(f"\n  Evaluation Metrics")
    print(f"    Silhouette Score     : {metrics['silhouette_score']:.4f}  (higher=better)")
    print(f"    Davies-Bouldin Index : {metrics['davies_bouldin_index']:.4f}  (lower=better)")
    print(f"    Calinski-Harabasz   : {metrics['calinski_harabasz_index']:.2f} (higher=better)")

    print(f"\n  Cluster Distribution")
    import numpy as np
    unique, counts = np.unique(labels, return_counts=True)
    from config import CLUSTER_NAMES
    for cid, cnt in zip(unique, counts):
        name = CLUSTER_NAMES.get(cid, f"Cluster {cid}")
        pct  = cnt / len(labels) * 100
        bar  = "█" * int(pct / 2)
        print(f"    [{cid}] {name:<25} {cnt:>5,} players  ({pct:5.1f}%)  {bar}")

    print(f"\n  Saved Artifacts")
    print(f"    Model    → models/kmeans_model.pkl")
    print(f"    Scaler   → models/scaler.pkl")
    print(f"    PCA 2D   → models/pca_2d.pkl")
    print(f"    PCA 3D   → models/pca_3d.pkl")
    print(f"    Charts   → outputs/ (10 PNG files)")
    print(f"    Profiles → outputs/cluster_profiles.csv")

    print(f"\n  API")
    print(f"    Start server : uvicorn api.main:app --reload --port 8000")
    print(f"    Swagger docs : http://localhost:8000/docs")
    print(f"    Dashboard    : open dashboard/index.html in a browser")

    print("\n" + "=" * 60)


def run_full_pipeline():
    """
    Execute every stage of the Gaming Player Segmentation project.

    Each stage's output feeds into the next:
      generate_dataset()
           ↓
      run_preprocessing_pipeline()  ← uses raw CSV
           ↓
      run_clustering_pipeline()     ← uses scaled features
           ↓
      run_all_visualisations()      ← uses labeled DataFrame + PCA coords
           ↓
      print_summary()               ← uses all results
    """

    # Record start time so we can report total runtime
    start_time = time.time()

    # -------------------------------------------------------------------------
    # STAGE 1: DATA GENERATION
    # -------------------------------------------------------------------------
    print_banner("STAGE 1 — DATA GENERATION")
    df_raw = generate_dataset()    # Returns a DataFrame with all players
    save_dataset(df_raw)           # Saves to data/raw_players.csv

    # -------------------------------------------------------------------------
    # STAGE 2: PREPROCESSING
    # -------------------------------------------------------------------------
    print_banner("STAGE 2 — PREPROCESSING")
    # run_preprocessing_pipeline() reads the CSV, cleans it, engineers features,
    # scales with StandardScaler, applies PCA, and saves all artifacts.
    # It returns a dict with everything the next stages need.
    preprocessing_result = run_preprocessing_pipeline()

    # Unpack frequently used values from the result dict
    df_processed  = preprocessing_result["df"]           # Cleaned DataFrame
    X_scaled      = preprocessing_result["X_scaled"]     # Scaled numpy array
    X_pca_2d      = preprocessing_result["X_pca_2d"]     # 2D PCA coordinates
    X_pca_3d      = preprocessing_result["X_pca_3d"]     # 3D PCA coordinates
    feature_cols  = preprocessing_result["feature_cols"] # Column names list

    # -------------------------------------------------------------------------
    # STAGE 3: CLUSTERING + EVALUATION
    # -------------------------------------------------------------------------
    print_banner("STAGE 3 — CLUSTERING & EVALUATION")
    cluster_result = run_clustering_pipeline(
        X_scaled      = X_scaled,
        X_pca_2d      = X_pca_2d,
        df            = df_processed,
        feature_cols  = feature_cols,
    )

    # Unpack key outputs
    labels     = cluster_result["labels"]        # Cluster label per player
    df_labeled = cluster_result["df_labeled"]    # DataFrame with "cluster" column
    profiles   = cluster_result["profiles"]      # Feature means per cluster

    # -------------------------------------------------------------------------
    # STAGE 4: VISUALISATION
    # -------------------------------------------------------------------------
    print_banner("STAGE 4 — VISUALISATIONS")
    run_all_visualisations(
        df_raw       = df_raw,
        df_labeled   = df_labeled,
        X_pca_2d     = X_pca_2d,
        X_pca_3d     = X_pca_3d,
        labels       = labels,
        profiles     = profiles,
        feature_cols = feature_cols,
    )

    # -------------------------------------------------------------------------
    # STAGE 5: SUMMARY REPORT
    # -------------------------------------------------------------------------
    elapsed = time.time() - start_time
    print_summary(cluster_result, preprocessing_result)
    print(f"\n  Total runtime: {elapsed:.1f} seconds")
    print("\n  Pipeline complete! ✓\n")


# Only run when this script is executed directly
if __name__ == "__main__":
    run_full_pipeline()
