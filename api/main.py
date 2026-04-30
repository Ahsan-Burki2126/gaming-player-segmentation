"""
=============================================================================
FILE: api/main.py
PURPOSE: FastAPI REST API that serves the trained K-Means model.

FIXES IN THIS VERSION:
  1. prepare_features() now computes the 5 engineered features before scaling
     so the feature vector has 23 columns, matching what the scaler expects.
  2. Pydantic v2: replaced .dict() with .model_dump() and replaced
     the inner Config class with model_config dict.
  3. Dashboard is now served directly by FastAPI at GET /dashboard
     so there are no file:// security origin errors.

TO RUN:
  cd gaming_segmentation
  python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

THEN OPEN IN BROWSER:
  Dashboard  → http://localhost:8000/dashboard
  Swagger UI → http://localhost:8000/docs
=============================================================================
"""

# --- Standard library --------------------------------------------------------
import os
import sys

# --- Third-party -------------------------------------------------------------
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse   # For serving the dashboard HTML
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from fastapi.middleware.cors import CORSMiddleware

# --- Add src to path so config.py can be imported ---------------------------
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from config import MODELS_DIR, CLUSTER_NAMES, FEATURE_COLUMNS, OPTIMAL_K

# =============================================================================
# APP INITIALISATION
# =============================================================================

app = FastAPI(
    title="Gaming Player Segmentation API",
    description="Classifies gaming players into behavioural segments using K-Means.",
    version="1.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# MODEL LOADING
# =============================================================================

def load_artifacts() -> dict:
    artifacts = {}
    model_path = os.path.join(MODELS_DIR, "kmeans_model.pkl")
    if os.path.exists(model_path):
        artifacts["model"] = joblib.load(model_path)
        print(f"✓ Loaded model: {model_path}")
    else:
        print(f"⚠ Model not found at {model_path}")
        artifacts["model"] = None

    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    if os.path.exists(scaler_path):
        artifacts["scaler"] = joblib.load(scaler_path)
        print(f"✓ Loaded scaler: {scaler_path}")
    else:
        artifacts["scaler"] = None

    return artifacts

ARTIFACTS = load_artifacts()

# =============================================================================
# PYDANTIC MODELS  (Pydantic v2 compatible)
# =============================================================================

class PlayerFeatures(BaseModel):
    """Input schema for a single player's stats."""
    total_sessions:              int   = Field(..., ge=1,   le=2000)
    avg_session_duration_min:    float = Field(..., ge=5,   le=360)
    total_playtime_hours:        float = Field(..., ge=1,   le=5000)
    kill_death_ratio:            float = Field(..., ge=0.1, le=10.0)
    win_rate:                    float = Field(..., ge=0.0, le=1.0)
    avg_score_per_match:         int   = Field(..., ge=100, le=10000)
    matches_played:              int   = Field(..., ge=1,   le=5000)
    headshot_rate:               float = Field(..., ge=0.0, le=1.0)
    avg_damage_per_match:        int   = Field(..., ge=50,  le=5000)
    team_play_score:             float = Field(..., ge=0,   le=100)
    rage_quit_rate:              float = Field(..., ge=0.0, le=1.0)
    purchase_count:              int   = Field(..., ge=0,   le=200)
    days_since_last_login:       int   = Field(..., ge=0,   le=730)
    friend_count:                int   = Field(..., ge=0,   le=500)
    tournament_participations:   int   = Field(..., ge=0,   le=100)
    level:                       int   = Field(..., ge=1,   le=100)
    achievements_unlocked:       int   = Field(..., ge=0,   le=200)
    preferred_mode_encoded:      int   = Field(..., ge=0,   le=4)

    # Pydantic v2: use model_config dict instead of inner Config class
    model_config = {
        "json_schema_extra": {
            "example": {
                "total_sessions": 300,
                "avg_session_duration_min": 120.0,
                "total_playtime_hours": 500.0,
                "kill_death_ratio": 2.8,
                "win_rate": 0.62,
                "avg_score_per_match": 3200,
                "matches_played": 800,
                "headshot_rate": 0.45,
                "avg_damage_per_match": 1800,
                "team_play_score": 30.0,
                "rage_quit_rate": 0.05,
                "purchase_count": 5,
                "days_since_last_login": 2,
                "friend_count": 20,
                "tournament_participations": 18,
                "level": 85,
                "achievements_unlocked": 90,
                "preferred_mode_encoded": 3,
            }
        }
    }


class PredictionResponse(BaseModel):
    cluster_id:       int        = Field(..., description="Cluster index (0 to K-1)")
    cluster_name:     str        = Field(..., description="Human-readable cluster name")
    confidence_note:  str        = Field(..., description="Notes on confidence")
    insights:         List[str]  = Field(..., description="Personalisation recommendations")
    features_received: int       = Field(..., description="Number of features processed")


class BatchPredictionRequest(BaseModel):
    players: List[PlayerFeatures]


class BatchPredictionResponse(BaseModel):
    total_players: int
    predictions:   List[Dict[str, Any]]


# =============================================================================
# FEATURE ENGINEERING + PREDICTION LOGIC
# =============================================================================

def prepare_features(player: PlayerFeatures) -> np.ndarray:
    """
    Build the full 23-feature vector the scaler expects.

    WHY 23 and not 18?
      During training, preprocessing.py engineered 5 extra features
      (engagement_score, skill_composite, social_index,
       monetisation_rate, churn_risk_score) and then scaled ALL 23 together.
      The saved scaler therefore expects exactly 23 columns in the same order.
      If we only send 18 raw features we get:
        "X has 18 features, but StandardScaler is expecting 23 features"

    FIX:
      Reproduce the same 5 engineering formulas here before calling transform().
      The formulas use fixed-maximum normalisation (e.g. /2000, /5000)
      instead of df.max() because we only have 1 row — df.max() on a single
      row would always equal itself and give wrong results.
    """
    # Pydantic v2: use .model_dump() (replaces deprecated .dict())
    d = player.model_dump()
    df = pd.DataFrame([d])

    # ── Engineered feature 1: engagement_score ──────────────────────────────
    # Weighted activity composite. Normalised by domain maximums (not df.max).
    df["engagement_score"] = (
        (df["total_sessions"]       / 2000) * 0.4 +
        (df["total_playtime_hours"] / 5000) * 0.4 +
        (df["matches_played"]       / 5000) * 0.2
    ).round(4)

    # ── Engineered feature 2: skill_composite ───────────────────────────────
    # Weighted blend of the 3 skill indicators, all normalised to 0–1.
    df["skill_composite"] = (
        (df["kill_death_ratio"] / 10.0) * 0.40 +
        df["win_rate"]                  * 0.35 +
        df["headshot_rate"]             * 0.25
    ).round(4)

    # ── Engineered feature 3: social_index ──────────────────────────────────
    df["social_index"] = (
        (df["friend_count"]    / 500)   * 0.50 +
        (df["team_play_score"] / 100.0) * 0.50
    ).round(4)

    # ── Engineered feature 4: monetisation_rate ─────────────────────────────
    # Purchases per session. np.where avoids division-by-zero.
    df["monetisation_rate"] = np.where(
        df["total_sessions"] > 0,
        (df["purchase_count"] / df["total_sessions"]).round(4),
        0
    )

    # ── Engineered feature 5: churn_risk_score ──────────────────────────────
    df["churn_risk_score"] = (
        (df["days_since_last_login"] / 730) * 0.60 +
        df["rage_quit_rate"]                * 0.20 +
        (1 - df["engagement_score"])        * 0.20
    ).round(4)

    # ── Build final column list (must match training order exactly) ──────────
    engineered_cols = [
        "engagement_score", "skill_composite",
        "social_index", "monetisation_rate", "churn_risk_score"
    ]
    all_cols = FEATURE_COLUMNS + engineered_cols   # 18 + 5 = 23

    X = df[all_cols].values   # Shape: (1, 23)

    # ── Scale using the stored scaler ────────────────────────────────────────
    # transform() applies the mean/std computed during training.
    # Never use fit_transform() here — it would refit on 1 row.
    scaler = ARTIFACTS.get("scaler")
    if scaler is not None:
        X = scaler.transform(X)

    return X


def get_insights(cluster_id: int, player: PlayerFeatures) -> List[str]:
    """Return personalised action recommendations for the predicted cluster."""
    insights_map = {
        0: [
            "Send a 'Welcome back' push notification after 3 days inactive",
            "Recommend beginner-friendly modes to reduce frustration",
            "Offer a starter bundle discount to encourage first purchase",
            "Match with similarly skilled players to improve win rate",
        ],
        1: [
            "Prioritise ranked queue placement during peak hours",
            "Highlight new competitive season rewards in the UI",
            "Offer tournament entry discounts — this player loves competing",
            "Show K/D and win-rate progression charts to fuel motivation",
        ],
        2: [
            "Promote clan and guild creation features prominently",
            "Send push notifications when friends come online",
            "Offer XP bonuses for team-play assists and revives",
            "Feature this player in community leaderboards",
        ],
        3: [
            "Surface new cosmetic bundles and limited-time offers first",
            "Offer loyalty points or VIP tier status to retain spending",
            "Personalise the in-game shop based on purchase history",
            "Send early access alerts for new DLC and seasonal content",
        ],
        4: [
            "Re-engagement campaign: 'A lot has changed since you left!'",
            "Offer a returning-player XP boost for the first week back",
            "Highlight new content and seasons added since last login",
            "Suggest a casual mode to ease back in without ranked pressure",
        ],
    }
    base = insights_map.get(cluster_id, ["No specific insights available."])
    if player.days_since_last_login > 60:
        base.insert(0, f"⚠ Inactive for {player.days_since_last_login} days — high churn risk")
    return base


# =============================================================================
# DASHBOARD HTML  (served directly to avoid file:// CORS errors)
# =============================================================================

def get_dashboard_html() -> str:
    """
    Return the dashboard HTML as a string so FastAPI can serve it
    at GET /dashboard over HTTP — bypassing the browser's
    file:// same-origin security restriction.
    """
    # Path to the static HTML file sitting next to this api/ folder
    html_path = os.path.join(os.path.dirname(__file__), "..", "dashboard", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Dashboard file not found</h1>"


# =============================================================================
# API ENDPOINTS
# =============================================================================

@app.get("/", tags=["Health"])
def health_check():
    """Health check — returns model status."""
    return {
        "status": "healthy" if ARTIFACTS.get("model") else "degraded",
        "model_loaded": ARTIFACTS.get("model") is not None,
        "optimal_k": OPTIMAL_K,
        "version": "1.1.0",
    }


@app.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
def serve_dashboard():
    """
    Serve the interactive dashboard over HTTP.

    WHY THIS ENDPOINT EXISTS:
      Browsers block fetch() calls from pages loaded via file:// URLs
      (they get a 'unique security origin' error and cannot reach localhost:8000).
      By serving the dashboard through the API itself at /dashboard,
      the page is loaded from http://localhost:8000 and fetch() calls
      to the same origin work perfectly.

    USAGE: Open http://localhost:8000/dashboard in your browser.
    """
    return HTMLResponse(content=get_dashboard_html())


@app.get("/clusters", tags=["Clusters"])
def get_clusters():
    """Return all cluster IDs, names, and descriptions."""
    descriptions = {
        0: "Low-activity players who play casually and rarely spend money.",
        1: "Highly skilled players focused on ranked and competitive modes.",
        2: "Socially driven players who value teamwork and friend networks.",
        3: "High-spending players who frequently purchase in-game content.",
        4: "Veterans with high playtime history who have become inactive.",
    }
    return {
        "total_clusters": OPTIMAL_K,
        "clusters": [
            {
                "id": cid,
                "name": CLUSTER_NAMES.get(cid, f"Cluster {cid}"),
                "description": descriptions.get(cid, ""),
            }
            for cid in sorted(CLUSTER_NAMES.keys())
        ]
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict_single(player: PlayerFeatures):
    """Classify a single player into a behavioural cluster."""
    model = ARTIFACTS.get("model")
    if model is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded. Run training pipeline first.")
    try:
        X          = prepare_features(player)                    # (1, 23)
        cluster_id = int(model.predict(X)[0])
        return PredictionResponse(
            cluster_id        = cluster_id,
            cluster_name      = CLUSTER_NAMES.get(cluster_id, f"Cluster {cluster_id}"),
            confidence_note   = "K-Means assigns hard membership. Use HDBSCAN for probabilities.",
            insights          = get_insights(cluster_id, player),
            features_received = int(X.shape[1]),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(request: BatchPredictionRequest):
    """Classify multiple players in one call."""
    model = ARTIFACTS.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        X_all      = np.vstack([prepare_features(p) for p in request.players])
        all_labels = model.predict(X_all)
        predictions = [
            {
                "player_index": i,
                "cluster_id":   int(label),
                "cluster_name": CLUSTER_NAMES.get(int(label), f"Cluster {label}"),
                "insights":     get_insights(int(label), player)[:2],
            }
            for i, (player, label) in enumerate(zip(request.players, all_labels))
        ]
        return BatchPredictionResponse(
            total_players=len(request.players),
            predictions=predictions,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats", tags=["Stats"])
def get_cluster_stats():
    """Return cluster feature profiles from training."""
    profile_path = os.path.join(
        os.path.dirname(__file__), "..", "outputs", "cluster_profiles.csv"
    )
    if not os.path.exists(profile_path):
        raise HTTPException(status_code=404,
                            detail="Run the training pipeline first.")
    df = pd.read_csv(profile_path, index_col=0)
    df.index = df.index.map(lambda x: CLUSTER_NAMES.get(int(x), f"Cluster {x}"))
    return {"cluster_profiles": df.round(3).to_dict(orient="index")}