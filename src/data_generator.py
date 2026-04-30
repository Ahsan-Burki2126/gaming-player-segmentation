"""
=============================================================================
FILE: data_generator.py
PURPOSE: Generates a realistic synthetic dataset of gaming player profiles.
         Real gaming datasets are private (Riot, Steam, etc. don't share them),
         so we simulate one that mirrors real-world distributions.

WHY SYNTHETIC DATA?
  - Full control over feature distributions and cluster structure
  - No privacy / licensing issues
  - Reproducible with a fixed seed
  - Can inject known ground-truth clusters to validate our model

HOW IT WORKS:
  We define 5 player "archetypes". Each archetype has its own statistical
  distributions (mean, std) for every feature. We sample from those
  distributions using NumPy, then combine everything into one DataFrame
  and shuffle it so the archetypes are mixed together — just like real data.
=============================================================================
"""

# --- Standard library imports ------------------------------------------------
import os       # File path operations
import warnings # Suppress non-critical warnings during generation

# --- Third-party imports -----------------------------------------------------
import numpy as np          # Numerical computing: arrays, random sampling
import pandas as pd         # DataFrame creation and manipulation
from faker import Faker     # Generates realistic fake names, emails, etc.

# --- Internal imports --------------------------------------------------------
from config import (
    DATA_DIR,       # Where to save the output CSV
    NUM_PLAYERS,    # Total players to generate
    RANDOM_SEED,    # For reproducibility
)

# Suppress pandas FutureWarning messages that aren't relevant here
warnings.filterwarnings("ignore")

# Initialise Faker with a fixed seed so player names are reproducible.
# "en_US" locale generates English names.
fake = Faker("en_US")
Faker.seed(RANDOM_SEED)

# Also seed NumPy's global random state for reproducibility
np.random.seed(RANDOM_SEED)


# =============================================================================
# ARCHETYPE DEFINITIONS
# Each archetype is a dictionary mapping feature names to (mean, std) tuples.
# np.random.normal(mean, std, n) will sample n values from that distribution.
# std (standard deviation) controls how spread out the values are.
# =============================================================================

ARCHETYPES = {

    # -------------------------------------------------------------------------
    # ARCHETYPE 0: Casual Explorers
    # Players who play occasionally, don't take the game seriously,
    # have low skill metrics, and rarely spend money.
    # -------------------------------------------------------------------------
    "Casual Explorers": {
        "proportion": 0.25,              # 25% of total players
        "total_sessions":               (40,   15),   # ~40 sessions on average
        "avg_session_duration_min":     (35,   10),   # ~35 min per session
        "total_playtime_hours":         (20,    8),   # ~20 hours total
        "kill_death_ratio":             (0.7,  0.2),  # Die more than they kill
        "win_rate":                     (0.38, 0.07), # Win ~38% of matches
        "avg_score_per_match":          (800,  200),  # Below average scores
        "matches_played":               (60,   25),   # ~60 matches total
        "headshot_rate":                (0.10, 0.05), # Low precision aiming
        "avg_damage_per_match":         (300,  80),   # Low damage output
        "team_play_score":              (35,   12),   # Mostly solo-minded
        "rage_quit_rate":               (0.15, 0.07), # Quits sometimes
        "purchase_count":               (1,     1),   # Rarely buys anything
        "days_since_last_login":        (25,   15),   # Semi-inactive
        "friend_count":                 (8,     5),   # Few friends
        "tournament_participations":    (1,     1),   # Almost never competes
        "level":                        (12,    6),   # Low level
        "achievements_unlocked":        (8,     5),   # Few achievements
    },

    # -------------------------------------------------------------------------
    # ARCHETYPE 1: Competitive Grinders
    # Highly skilled, play long sessions daily, focused on ranked games.
    # Low social engagement but very high performance metrics.
    # -------------------------------------------------------------------------
    "Competitive Grinders": {
        "proportion": 0.20,
        "total_sessions":               (300,  60),
        "avg_session_duration_min":     (120,  30),
        "total_playtime_hours":         (500,  100),
        "kill_death_ratio":             (2.8,  0.5),  # Kills far more than dies
        "win_rate":                     (0.62, 0.08), # Wins most matches
        "avg_score_per_match":          (3200, 500),
        "matches_played":               (800,  150),
        "headshot_rate":                (0.45, 0.08), # High precision
        "avg_damage_per_match":         (1800, 300),
        "team_play_score":              (30,   15),   # Lone wolf mentality
        "rage_quit_rate":               (0.05, 0.03), # Rarely quits
        "purchase_count":               (5,    3),
        "days_since_last_login":        (2,    2),    # Plays almost daily
        "friend_count":                 (20,   10),
        "tournament_participations":    (18,   8),    # Loves competing
        "level":                        (85,   12),
        "achievements_unlocked":        (90,   20),
    },

    # -------------------------------------------------------------------------
    # ARCHETYPE 2: Social Butterflies
    # Play primarily to socialise. Average skill but very high team scores,
    # friend counts, and they love group modes.
    # -------------------------------------------------------------------------
    "Social Butterflies": {
        "proportion": 0.20,
        "total_sessions":               (150,  40),
        "avg_session_duration_min":     (75,   20),
        "total_playtime_hours":         (180,  50),
        "kill_death_ratio":             (1.1,  0.3),
        "win_rate":                     (0.48, 0.07),
        "avg_score_per_match":          (1600, 300),
        "matches_played":               (350,  80),
        "headshot_rate":                (0.18, 0.06),
        "avg_damage_per_match":         (900,  150),
        "team_play_score":              (82,   10),   # Very team-oriented
        "rage_quit_rate":               (0.04, 0.02), # Stays in matches
        "purchase_count":               (8,    4),    # Buys social/cosmetic items
        "days_since_last_login":        (5,    4),
        "friend_count":                 (75,   20),   # Large friend network
        "tournament_participations":    (6,    4),
        "level":                        (45,   15),
        "achievements_unlocked":        (50,   18),
    },

    # -------------------------------------------------------------------------
    # ARCHETYPE 3: Whale Spenders
    # Big spenders on in-game purchases. Moderate-to-high skill, very active,
    # often buy premium content and battle passes.
    # -------------------------------------------------------------------------
    "Whale Spenders": {
        "proportion": 0.15,
        "total_sessions":               (200,  50),
        "avg_session_duration_min":     (90,   25),
        "total_playtime_hours":         (350,  80),
        "kill_death_ratio":             (1.5,  0.4),
        "win_rate":                     (0.52, 0.07),
        "avg_score_per_match":          (2000, 400),
        "matches_played":               (500,  100),
        "headshot_rate":                (0.25, 0.07),
        "avg_damage_per_match":         (1100, 200),
        "team_play_score":              (55,   15),
        "rage_quit_rate":               (0.06, 0.03),
        "purchase_count":               (45,   15),   # The defining feature
        "days_since_last_login":        (4,    3),
        "friend_count":                 (35,   12),
        "tournament_participations":    (8,    5),
        "level":                        (60,   15),
        "achievements_unlocked":        (70,   20),
    },

    # -------------------------------------------------------------------------
    # ARCHETYPE 4: Burnout Veterans
    # Once highly active players who have drifted away. High historical stats
    # (level, achievements) but very high days_since_last_login.
    # -------------------------------------------------------------------------
    "Burnout Veterans": {
        "proportion": 0.20,
        "total_sessions":               (400,  80),
        "avg_session_duration_min":     (95,   25),
        "total_playtime_hours":         (600,  120),
        "kill_death_ratio":             (1.8,  0.4),
        "win_rate":                     (0.55, 0.07),
        "avg_score_per_match":          (2400, 500),
        "matches_played":               (900,  200),
        "headshot_rate":                (0.30, 0.08),
        "avg_damage_per_match":         (1300, 250),
        "team_play_score":              (50,   18),
        "rage_quit_rate":               (0.08, 0.04),
        "purchase_count":               (12,   6),
        "days_since_last_login":        (90,   30),   # The defining feature
        "friend_count":                 (30,   12),
        "tournament_participations":    (20,   8),
        "level":                        (95,   8),    # Max-level veterans
        "achievements_unlocked":        (110,  20),
    },
}

# Game modes available on the platform. Players have a preferred mode.
GAME_MODES = ["Battle Royale", "Team Deathmatch", "Capture the Flag",
              "Ranked", "Co-op Campaign"]

# Subscription tiers available on the platform
SUBSCRIPTION_TIERS = ["Free", "Silver", "Gold", "Platinum"]


def generate_archetype(archetype_name: str, n_players: int) -> pd.DataFrame:
    """
    Generate n_players rows of data for a single archetype.

    Parameters
    ----------
    archetype_name : str
        Key in the ARCHETYPES dictionary (e.g. "Casual Explorers")
    n_players : int
        Number of player rows to generate for this archetype

    Returns
    -------
    pd.DataFrame
        DataFrame with one row per player and all feature columns populated.

    Notes
    -----
    np.clip is used on every column to prevent physically impossible values
    (e.g. negative kill-death ratios, win rates above 1.0).
    """
    # Retrieve the distribution parameters for this archetype
    params = ARCHETYPES[archetype_name]

    # --- Generate numeric features from normal distributions -----------------
    # np.random.normal(mean, std, size) samples 'size' values from a Gaussian.
    # np.clip(array, min_val, max_val) clamps values to a valid range.

    df = pd.DataFrame()

    # Unique player ID — a UUID-style string for each player
    df["player_id"] = [fake.uuid4() for _ in range(n_players)]

    # Player username — realistic-looking fake username
    df["username"] = [fake.user_name() for _ in range(n_players)]

    # Player age — uniformly sampled between 13 and 45
    df["age"] = np.random.randint(13, 46, size=n_players)

    # Country — random country from Faker
    df["country"] = [fake.country() for _ in range(n_players)]

    # Preferred game mode — randomly assigned from GAME_MODES list.
    # Competitive Grinders lean toward Ranked; others are more random.
    if archetype_name == "Competitive Grinders":
        # 60% chance of preferring Ranked for this archetype
        modes = np.random.choice(
            GAME_MODES,
            size=n_players,
            p=[0.10, 0.10, 0.10, 0.60, 0.10]
        )
    elif archetype_name == "Social Butterflies":
        modes = np.random.choice(
            GAME_MODES,
            size=n_players,
            p=[0.20, 0.30, 0.25, 0.10, 0.15]
        )
    else:
        modes = np.random.choice(GAME_MODES, size=n_players)
    df["preferred_mode"] = modes

    # Encode preferred_mode as an integer for use in clustering.
    # Label encoding: "Battle Royale"=0, "Team Deathmatch"=1, etc.
    mode_mapping = {mode: i for i, mode in enumerate(GAME_MODES)}
    df["preferred_mode_encoded"] = df["preferred_mode"].map(mode_mapping)

    # Subscription tier — Whale Spenders lean toward higher tiers
    if archetype_name == "Whale Spenders":
        tiers = np.random.choice(
            SUBSCRIPTION_TIERS, size=n_players, p=[0.05, 0.10, 0.35, 0.50]
        )
    else:
        tiers = np.random.choice(
            SUBSCRIPTION_TIERS, size=n_players, p=[0.50, 0.25, 0.15, 0.10]
        )
    df["subscription_tier"] = tiers

    # --- All numeric gameplay features ---------------------------------------
    # For each feature, sample from a normal distribution then clip to valid range.

    df["total_sessions"] = np.clip(
        np.random.normal(*params["total_sessions"], n_players), 1, 2000
    ).astype(int)

    df["avg_session_duration_min"] = np.clip(
        np.random.normal(*params["avg_session_duration_min"], n_players), 5, 360
    ).round(1)

    df["total_playtime_hours"] = np.clip(
        np.random.normal(*params["total_playtime_hours"], n_players), 1, 5000
    ).round(1)

    df["kill_death_ratio"] = np.clip(
        np.random.normal(*params["kill_death_ratio"], n_players), 0.1, 10.0
    ).round(2)

    # Win rate must be between 0.0 and 1.0 (it's a proportion)
    df["win_rate"] = np.clip(
        np.random.normal(*params["win_rate"], n_players), 0.0, 1.0
    ).round(3)

    df["avg_score_per_match"] = np.clip(
        np.random.normal(*params["avg_score_per_match"], n_players), 100, 10000
    ).astype(int)

    df["matches_played"] = np.clip(
        np.random.normal(*params["matches_played"], n_players), 1, 5000
    ).astype(int)

    # Headshot rate: proportion of kills that hit the head — range 0 to 1
    df["headshot_rate"] = np.clip(
        np.random.normal(*params["headshot_rate"], n_players), 0.0, 1.0
    ).round(3)

    df["avg_damage_per_match"] = np.clip(
        np.random.normal(*params["avg_damage_per_match"], n_players), 50, 5000
    ).astype(int)

    # Team play score: 0–100 composite score of assists, revives, etc.
    df["team_play_score"] = np.clip(
        np.random.normal(*params["team_play_score"], n_players), 0, 100
    ).round(1)

    # Rage quit rate: proportion of matches abandoned — range 0 to 1
    df["rage_quit_rate"] = np.clip(
        np.random.normal(*params["rage_quit_rate"], n_players), 0.0, 1.0
    ).round(3)

    df["purchase_count"] = np.clip(
        np.random.normal(*params["purchase_count"], n_players), 0, 200
    ).astype(int)

    df["days_since_last_login"] = np.clip(
        np.random.normal(*params["days_since_last_login"], n_players), 0, 730
    ).astype(int)

    df["friend_count"] = np.clip(
        np.random.normal(*params["friend_count"], n_players), 0, 500
    ).astype(int)

    df["tournament_participations"] = np.clip(
        np.random.normal(*params["tournament_participations"], n_players), 0, 100
    ).astype(int)

    df["level"] = np.clip(
        np.random.normal(*params["level"], n_players), 1, 100
    ).astype(int)

    df["achievements_unlocked"] = np.clip(
        np.random.normal(*params["achievements_unlocked"], n_players), 0, 200
    ).astype(int)

    # --- Inject realistic missing values -------------------------------------
    # Real datasets always have missing data. We randomly nullify ~2% of values
    # in a few columns to simulate this for cleaning practice.
    for col in ["kill_death_ratio", "avg_damage_per_match", "headshot_rate",
                "team_play_score", "purchase_count"]:
        # Create a boolean mask: True for ~2% of rows
        mask = np.random.rand(n_players) < 0.02
        # Set those positions to NaN (Not a Number — pandas missing value marker)
        df.loc[mask, col] = np.nan

    # --- Store the true archetype label (for validation only) ----------------
    # In a real project you wouldn't have this — it's the "answer key" we'll
    # use later to validate whether K-Means found the right groups.
    df["true_archetype"] = archetype_name

    return df


def generate_dataset() -> pd.DataFrame:
    """
    Generate the full dataset by combining all archetypes.

    Returns
    -------
    pd.DataFrame
        Shuffled DataFrame containing all players from all archetypes.
        Shape: (NUM_PLAYERS, ~25 columns)
    """
    print(f"Generating dataset with {NUM_PLAYERS} players across 5 archetypes...")
    print("-" * 60)

    all_frames = []  # List to collect each archetype's DataFrame

    for archetype_name, params in ARCHETYPES.items():
        # Calculate how many players to generate for this archetype.
        # int(proportion * total) gives the count.
        n = int(params["proportion"] * NUM_PLAYERS)
        print(f"  → Generating {n:,} players for archetype: {archetype_name}")

        # Generate data for this archetype and add to our list
        df_archetype = generate_archetype(archetype_name, n)
        all_frames.append(df_archetype)

    # pd.concat stacks all DataFrames vertically (row-wise).
    # ignore_index=True resets the row index from 0 to total_rows-1.
    df_full = pd.concat(all_frames, ignore_index=True)

    # Shuffle the rows so archetypes aren't grouped together.
    # frac=1 means "sample 100% of rows" (i.e. shuffle everything).
    # reset_index(drop=True) resets index after shuffling.
    df_full = df_full.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"\n✓ Dataset generated: {df_full.shape[0]:,} rows × {df_full.shape[1]} columns")
    print(f"  Missing values: {df_full.isnull().sum().sum()} cells")
    return df_full


def save_dataset(df: pd.DataFrame, filename: str = "raw_players.csv") -> str:
    """
    Save the generated DataFrame to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to save.
    filename : str
        Name of the output file (saved inside DATA_DIR).

    Returns
    -------
    str
        Full path to the saved file.
    """
    # Create the data directory if it doesn't already exist.
    # exist_ok=True prevents an error if the folder is already there.
    os.makedirs(DATA_DIR, exist_ok=True)

    # Build the full file path by joining the directory and filename
    filepath = os.path.join(DATA_DIR, filename)

    # index=False prevents pandas from writing the row index as a column
    df.to_csv(filepath, index=False)
    print(f"✓ Dataset saved to: {filepath}")
    return filepath


# =============================================================================
# SCRIPT ENTRY POINT
# This block only runs when you execute: python data_generator.py
# It does NOT run when this file is imported by another module.
# =============================================================================
if __name__ == "__main__":
    df = generate_dataset()   # Generate the data
    save_dataset(df)           # Save to CSV
    print("\nSample rows:")
    # Display a few rows for a quick sanity check
    print(df[["username", "level", "kill_death_ratio", "purchase_count",
              "true_archetype"]].head(10).to_string(index=False))
