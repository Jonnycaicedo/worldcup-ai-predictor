# Handoffs — Final Summary

## Project Overview

World Cup AI Predictor — an ML-powered web app that predicts match outcomes (win/draw/loss) using historical World Cup data from 2010–2022. Built with a scraper → preprocessor → ensemble model (Random Forest + XGBoost) → Flask web dashboard pipeline.

---

## All Components Built

### 1. Scraper — `src/data/scraper.py`
- `WorldCupScraper` scrapes Wikipedia match data for any FIFA World Cup year.
- Parses group stage (8 group tables with alternating date/match rows) and knockout bracket via `pd.read_html` with column-position extraction.
- Returns DataFrame: `year, date, team1, team2, score1, score2, stage`.
- Handles penalty shootout notation `(p)`, en-dash scores, rowspan dedup.
- Raw CSVs saved: `data/raw/worldcup_{2010,2014,2018,2022}.csv` (64 matches each).

### 2. Preprocessor — `src/features/preprocessor.py`
- `WorldCupPreprocessor` loads raw CSVs and computes feature matrix.
- Rolling features: `goals_scored_last5`, `goals_conceded_last5`, `win_rate_last10`, `draw_rate_last10` (within-tournament only).
- Static lookup features: FIFA rankings + Elo ratings (hardcoded dicts for ~40 teams per year, defaults: rank=50, elo=1700).
- `world_cup_experience` (cumulative prior WC matches per team).
- `home_advantage` (1/-1/0 based on host nation and fixture order).
- Features saved: `data/processed/features.csv` (256 rows, 22 columns).

### 3. Predictor — `src/models/predictor.py`
- `WorldCupPredictor` trains an ensemble of:
  - **RandomForestClassifier** (n_estimators=200, random_state=42)
  - **XGBClassifier** with GridSearchCV (n_estimators, max_depth, learning_rate, subsample)
  - **Soft-voting ensemble**: `(RF_proba + XGB_proba) / 2`
- Time-series split: trains on 2010+2014+2018, validates on 2022.
- `predict_match(team1, team2, is_home)` returns `{win, draw, loss}` probabilities summing to 1.
- Per-team statistics stored from training data for feature vector construction.

### 4. Web App — `src/web/app.py`
- Flask `create_app()` factory loading model from `models/ensemble.pkl`.
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"win": ..., "draw": ..., "loss": ...}`
- `GET /teams` → list of 53 known team names
- `GET /h2h?team1=X&team2=Y` → H2H match history from features.csv
- `GET /` → renders dashboard template

### 5. Dashboard — `src/web/templates/index.html`
- Single-page responsive dashboard with Plotly.js.
- Team dropdowns (53 teams) + Predict button → bar chart (green/yellow/red).
- Auto-loading H2H table on team selection.
- **Simulate Group**: pick 4 teams, runs all 6 pairwise predictions, generates round-robin points table with standings.

### 6. CI — `.github/workflows/ci.yml`
- `test` job (windows-latest): flake8 + mypy + pytest --cov
- `deploy` job (ubuntu-latest, main only): copies `index.html` to `public/`, deploys to GitHub Pages.

### 7. Tests — 33 total, all green
- `tests/test_scraper.py`: 6 tests (mocked HTML)
- `tests/test_preprocessor.py`: 8 tests (synthetic CSV)
- `tests/test_predictor.py`: 9 tests (RF, XGB, ensemble accuracy > 0.4, predict_match, metrics)
- `tests/test_api.py`: 10 tests (Flask test client: health, predict, H2H, errors, model loading)

---

## Model Performance

Validated on the 2022 World Cup (64 matches, time-series split):

| Model    | Accuracy | Brier  |
|----------|----------|--------|
| RF       | 0.5312   | 0.2029 |
| XGB      | **0.6094** | 0.1950 |
| Ensemble | 0.5781   | **0.1943** |

- XGB won on accuracy (best params: lr=0.01, max_depth=3, n_estimators=50, subsample=0.8).
- Ensemble had the best (lowest) Brier score (better calibrated).
- Baseline random accuracy for 3 classes: 0.333.

---

## Key Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Data source | Wikipedia HTML | Free, no auth, stable historical data |
| HTML parser | `html.parser` (BeautifulSoup) | More reliable than lxml for Wikipedia tag soup |
| Bracket parsing | `pd.read_html` | Handles colspan/rowspan better than DOM traversal |
| CSV schema | Flat, one row per match | Simple, no nested data |
| Scores | Integer only | Penalty shootout excluded; regulation/extra-time used |
| FIFA/Elo data | Hardcoded dicts | Simple, no external deps; future: JSON files |
| Rolling features | Within-tournament only | Reflects current form; cross-tournament would leak |
| Model | RF + XGB ensemble | Balances accuracy and calibration |
| Hyperparameter tuning | GridSearchCV | Simple, sufficient for small dataset (256 rows) |
| Web framework | Flask | Minimal, well-suited for small APIs |
| Frontend | Vanilla JS + Plotly.js | No build step, CDN-loaded, works on GitHub Pages |

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Scrape match data (optional — CSVs already saved)
python -c "from src.data.scraper import WorldCupScraper; WorldCupScraper().scrape_multiple([2010,2014,2018,2022])"

# 3. Preprocess features
python -c "from src.features.preprocessor import WorldCupPreprocessor; WorldCupPreprocessor().process().to_csv('data/processed/features.csv', index=False)"

# 4. Train model
python -c "
import pandas as pd, numpy as np, joblib
from src.models.predictor import WorldCupPredictor, FEATURE_COLS
df = pd.read_csv('data/processed/features.csv')
X = df[FEATURE_COLS + ['team1', 'team2']]
y = (df['score1'] - df['score2']).apply(lambda x: 0 if x > 0 else (1 if x == 0 else 2))
p = WorldCupPredictor(rf_n_estimators=200, random_state=42)
p.fit(X, y)
joblib.dump(p, 'models/ensemble.pkl')
"

# 5. Run the web app
python -m src.web.app

# 6. Open http://localhost:5000 in a browser

# 7. Run tests
pytest tests/ --cov=src
```

---

## Project Structure

```
worldcup-ai-predictor/
  .github/workflows/ci.yml   # CI + GitHub Pages deploy
  src/
    data/scraper.py           # Wikipedia scraper
    features/preprocessor.py  # Feature engineering
    models/predictor.py       # RF + XGB ensemble model
    web/app.py                # Flask API
    web/templates/index.html  # Dashboard UI
  tests/
    test_scraper.py           # 6 tests
    test_preprocessor.py      # 8 tests
    test_predictor.py         # 9 tests
    test_api.py               # 10 tests
  data/
    raw/worldcup_*.csv        # Scraped match data
    processed/features.csv    # Feature matrix (256 rows)
  models/
    ensemble.pkl              # Trained ensemble model
  requirements.txt
  README.md
```

---

## Status

All 7 issues implemented and closed. 33 tests passing. Model trained and saved. Dashboard functional with live predictions, H2H history, and group simulation. CI pipeline configured for Windows testing and GitHub Pages deployment.
