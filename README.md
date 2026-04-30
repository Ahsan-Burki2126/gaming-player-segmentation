# 🎮 Gaming Player Segmentation Engine

> **Unsupervised ML · K-Means Clustering · FastAPI Deployment**
> A complete end-to-end machine learning project for your portfolio.

***

## What This Project Does

This project clusters gaming platform players into **5 behavioural segments**
using K-Means clustering. Given a player's in-game statistics, the system
predicts which type of player they are and generates personalised
recommendations for product/marketing teams.

**The 5 Segments:**

| # | Segment              | Signature                                    |
| - | -------------------- | -------------------------------------------- |
| 0 | Casual Explorers     | Low playtime, low skill, occasional sessions |
| 1 | Competitive Grinders | High K/D, high win rate, daily grind         |
| 2 | Social Butterflies   | High team score, large friend network        |
| 3 | Whale Spenders       | High purchase count, active, moderate skill  |
| 4 | Burnout Veterans     | Max-level, high achievements, now inactive   |

***

## Project Structure

```
gaming_segmentation/
│
├── src/
│   ├── config.py            ← All constants and settings (edit this)
│   ├── data_generator.py    ← Generates synthetic player dataset
│   ├── preprocessing.py     ← Cleaning, feature engineering, scaling, PCA
│   ├── clustering.py        ← K-Means training, elbow, silhouette, evaluation
│   ├── visualisation.py     ← All EDA and cluster charts
│   └── main.py              ← Master pipeline runner (run this)
│
├── api/
│   └── main.py              ← FastAPI REST API for serving predictions
│
├── dashboard/
│   └── index.html           ← Interactive web dashboard
│
├── data/                    ← Generated CSV files (auto-created)
├── models/                  ← Saved .pkl model files (auto-created)
├── outputs/                 ← Charts and reports (auto-created)
│
├── requirements.txt
└── README.md
```

***

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
cd gaming_segmentation
python src/main.py
```

This runs all 4 stages in sequence:

* Stage 1 → generates `data/raw_players.csv` (5,000 players)

* Stage 2 → cleans data, engineers features, scales, runs PCA

* Stage 3 → trains K-Means, evaluates, profiles clusters

* Stage 4 → generates 10 charts in `outputs/`

### 3. Start the API server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the dashboard

Open `dashboard/index.html` in your browser.
Enter player stats and click **Predict Cluster**.

### 5. View auto-generated API docs

Navigate to: `http://localhost:8000/docs`

***

## What You Learn

| Concept                                                           | Where                          |
| ----------------------------------------------------------------- | ------------------------------ |
| Synthetic data generation with realistic distributions            | `data_generator.py`            |
| Data cleaning: deduplication, missing values, IQR outlier removal | `preprocessing.py`             |
| Feature engineering: composite scores, derived metrics            | `preprocessing.py`             |
| StandardScaler — why and how                                      | `preprocessing.py`             |
| PCA — dimensionality reduction for visualisation                  | `preprocessing.py`             |
| K-Means algorithm and hyperparameters                             | `clustering.py`                |
| Elbow method for choosing K                                       | `clustering.py`                |
| Silhouette score and silhouette diagram                           | `clustering.py`                |
| Davies-Bouldin and Calinski-Harabasz metrics                      | `clustering.py`                |
| Cluster profiling and naming                                      | `clustering.py`                |
| EDA visualisations: histograms, heatmaps, box plots               | `visualisation.py`             |
| PCA 2D and 3D scatter plots                                       | `visualisation.py`             |
| Radar charts for cluster personality                              | `visualisation.py`             |
| Saving/loading models with joblib                                 | `clustering.py`, `api/main.py` |
| FastAPI REST API with Pydantic validation                         | `api/main.py`                  |
| CORS middleware for browser-to-API calls                          | `api/main.py`                  |
| Batch prediction endpoint                                         | `api/main.py`                  |
| Vanilla JS dashboard with Fetch API                               | `dashboard/index.html`         |

***

## API Endpoints

| Method | Endpoint         | Description                        |
| ------ | ---------------- | ---------------------------------- |
| GET    | `/`              | Health check                       |
| GET    | `/clusters`      | List all clusters and descriptions |
| POST   | `/predict`       | Classify a single player           |
| POST   | `/predict/batch` | Classify multiple players          |
| GET    | `/stats`         | Cluster feature profiles           |
| GET    | `/docs`          | Swagger UI                         |

### Example prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "preferred_mode_encoded": 3
  }'
```

### Example response

```json
{
  "cluster_id": 1,
  "cluster_name": "Competitive Grinders",
  "confidence_note": "K-Means assigns hard cluster membership...",
  "insights": [
    "Prioritise placement into ranked queues during peak hours",
    "Highlight new competitive season rewards in the UI"
  ],
  "features_received": 18
}
```

***

## Configuration

All settings are in `src/config.py`. Key things to change:

```python
NUM_PLAYERS = 5000      # Dataset size
OPTIMAL_K   = 5         # Final number of clusters (change after elbow analysis)
CLUSTER_NAMES = { ... } # Rename clusters after profiling
```

***

## Generated Output Files

After running `python src/main.py`:

```
outputs/
  elbow_plot.png                  ← Inertia vs K
  silhouette_scores.png           ← Mean silhouette vs K
  silhouette_diagram_k5.png       ← Per-cluster silhouette blades
  pca_2d_clusters.png             ← 2D PCA scatter by cluster
  pca_3d_clusters.png             ← 3D PCA scatter
  cluster_sizes.png               ← Bar chart of cluster sizes
  cluster_heatmap.png             ← Feature profile heatmap
  cluster_radar.png               ← Radar charts per cluster
  feature_distributions.png       ← Histograms of all features
  correlation_heatmap.png         ← Feature correlation matrix
  missing_values.png              ← Missing data before cleaning
  feature_boxplots_by_cluster.png ← Box plots per cluster
  cluster_profiles.csv            ← Feature means per cluster
```

***

## Tech Stack

* **Python 3.10+**

* **scikit-learn** — K-Means, StandardScaler, PCA, metrics

* **pandas / numpy** — data manipulation

* **matplotlib / seaborn** — visualisation

* **Faker** — synthetic data generation

* **joblib** — model serialisation

* **FastAPI** — REST API

* **Pydantic** — data validation

* **uvicorn** — ASGI server
