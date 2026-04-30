"""
=============================================================================
FILE: config.py
PURPOSE: Central configuration file for the entire project.
         All constants, paths, and hyperparameters live here so you never
         have to hunt through multiple files to change a setting.
=============================================================================
"""

import os  # Standard library: operating system path utilities

# -----------------------------------------------------------------------------
# PROJECT PATHS
# All paths are defined relative to the project root so the project works
# on any machine regardless of where it is installed.
# -----------------------------------------------------------------------------

# os.path.dirname(__file__) → the directory THIS file is in  (project/src/)
# os.path.join(..., "..") → go one level up                  (project/)
# os.path.abspath(...)    → convert to absolute path          (/home/user/project/)
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Subdirectory where raw and processed data files are saved
DATA_DIR = os.path.join(BASE_DIR, "data")

# Subdirectory where trained model files (.pkl) are saved
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Subdirectory where output charts and reports are saved
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# -----------------------------------------------------------------------------
# DATA GENERATION SETTINGS
# Controls the synthetic dataset that simulates a real gaming platform.
# -----------------------------------------------------------------------------

# Total number of synthetic player records to generate
NUM_PLAYERS = 5000

# Seed for NumPy and Faker random generators.
# Using a fixed seed makes the dataset reproducible — every run produces
# the exact same data, which is important for consistent experiments.
RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# FEATURE COLUMNS
# These are the exact column names used throughout the pipeline.
# Defining them here avoids typos and makes renaming easy.
# -----------------------------------------------------------------------------

# Columns that will be used as input features for K-Means clustering.
# K-Means only works on numeric data, so categorical columns are excluded here
# and handled separately through encoding in the preprocessing step.
FEATURE_COLUMNS = [
    "total_sessions",           # How many times the player has played
    "avg_session_duration_min", # Average length of one gaming session (minutes)
    "total_playtime_hours",     # Cumulative hours played on the platform
    "kill_death_ratio",         # Kills divided by deaths — measures combat skill
    "win_rate",                 # Fraction of matches won (0.0 to 1.0)
    "avg_score_per_match",      # Average in-game score per match played
    "matches_played",           # Total number of matches the player has entered
    "headshot_rate",            # Fraction of kills that were headshots (0.0 to 1.0)
    "avg_damage_per_match",     # Average damage dealt to enemies per match
    "team_play_score",          # How often the player assists teammates (0–100)
    "rage_quit_rate",           # Fraction of matches the player abandoned early
    "purchase_count",           # Number of in-game purchases (skins, items, etc.)
    "days_since_last_login",    # Recency metric — higher means more inactive
    "friend_count",             # Number of friends on the platform
    "tournament_participations",# How many tournaments the player entered
    "level",                    # Current in-game level (progression metric)
    "achievements_unlocked",    # Number of achievements / badges earned
    "preferred_mode_encoded",   # Numerically encoded version of game mode preference
]

# -----------------------------------------------------------------------------
# PREPROCESSING SETTINGS
# -----------------------------------------------------------------------------

# Fraction of the dataset to set aside for any supervised validation steps.
# Not directly used by K-Means (unsupervised) but useful if you add a
# classifier later to predict cluster labels for new players.
TEST_SIZE = 0.2

# Number of principal components to keep after PCA dimensionality reduction.
# Reducing to 2 components lets us plot clusters on a 2D scatter plot.
# Reducing to 3 keeps more variance and is used for 3D visualizations.
PCA_COMPONENTS_2D = 2   # For 2D visualizations
PCA_COMPONENTS_3D = 3   # For 3D visualizations

# -----------------------------------------------------------------------------
# K-MEANS HYPERPARAMETERS
# -----------------------------------------------------------------------------

# Range of K values to test in the elbow method.
# We test K from 2 up to (but not including) K_MAX.
K_MIN = 2
K_MAX = 12  # So we test K = 2, 3, 4, ..., 11

# The final K value chosen after analysing the elbow and silhouette plots.
# Change this after running the elbow analysis notebook.
OPTIMAL_K = 5

# Number of times K-Means re-runs with different random centroid initialisations.
# The best result (lowest inertia) is kept. Higher = more reliable but slower.
N_INIT = 15

# Maximum number of assign→recompute iterations per K-Means run.
MAX_ITER = 500

# -----------------------------------------------------------------------------
# EVALUATION SETTINGS
# -----------------------------------------------------------------------------

# Minimum acceptable silhouette score. Silhouette ranges from -1 to 1.
# Scores above 0.5 indicate well-separated clusters.
# Scores below 0.2 suggest clusters are overlapping badly.
MIN_SILHOUETTE_SCORE = 0.20

# -----------------------------------------------------------------------------
# API SETTINGS
# -----------------------------------------------------------------------------

# Host address for the FastAPI server.
# "0.0.0.0" means "listen on all network interfaces" — accessible from outside.
API_HOST = "0.0.0.0"

# Port the FastAPI server listens on.
API_PORT = 8000

# Human-readable names assigned to each cluster after profiling.
# Index corresponds to cluster label (0, 1, 2, 3, 4).
# Change these after analysing cluster profiles in the notebook.
CLUSTER_NAMES = {
    0: "Casual Explorers",       # Low playtime, low skill, occasional sessions
    1: "Competitive Grinders",   # High K/D, high win rate, long sessions
    2: "Social Butterflies",     # High friend count, team play, moderate skill
    3: "Whale Spenders",         # High purchase count, moderate skill, very active
    4: "Burnout Veterans",       # High level + achievements but high inactivity
}
