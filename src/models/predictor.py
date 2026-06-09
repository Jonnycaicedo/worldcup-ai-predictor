import numpy as np
import pandas as pd
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

FEATURE_COLS = [
    "fifa_rank_team1", "fifa_rank_team2",
    "elo_team1", "elo_team2",
    "goals_scored_last5_team1", "goals_scored_last5_team2",
    "goals_conceded_last5_team1", "goals_conceded_last5_team2",
    "win_rate_last10_team1", "win_rate_last10_team2",
    "draw_rate_last10_team1", "draw_rate_last10_team2",
    "world_cup_experience_team1", "world_cup_experience_team2",
    "home_advantage",
]

XGB_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2],
    "subsample": [0.8, 1.0],
}


class WorldCupPredictor:
    def __init__(self, rf_n_estimators=100, random_state=42):
        self.rf = RandomForestClassifier(
            n_estimators=rf_n_estimators, random_state=random_state
        )
        self.xgb = None
        self.xgb_best_params_ = None
        self._team_stats = {}
        self._global_avg = {}
        self.accuracy_ = None
        self.brier_ = None
        self.rf_accuracy_ = None
        self.xgb_accuracy_ = None
        self.ensemble_accuracy_ = None
        self.rf_brier_ = None
        self.xgb_brier_ = None
        self.ensemble_brier_ = None

    def _tune_xgb(self, X_train, y_train):
        base = XGBClassifier(random_state=42, eval_metric="mlogloss", verbosity=0)
        grid = GridSearchCV(
            base, XGB_PARAM_GRID, cv=3, scoring="accuracy", n_jobs=-1
        )
        grid.fit(X_train, y_train)
        self.xgb = grid.best_estimator_
        self.xgb_best_params_ = grid.best_params_
        logger.info("XGB best params: %s", self.xgb_best_params_)

    def _compute_multiclass_brier(self, y_true, y_prob):
        classes = np.unique(y_true)
        return np.mean([
            brier_score_loss((y_true == c).astype(int), y_prob[:, c])
            for c in range(len(classes))
        ])

    def _ensemble_proba(self, X):
        rf_p = self.rf.predict_proba(X)
        if self.xgb is None:
            return rf_p
        xgb_p = self.xgb.predict_proba(X)
        return (rf_p + xgb_p) / 2.0

    def fit(self, X, y):
        logger.info("Training WorldCupPredictor (RF + XGB ensemble)...")

        X_feat = X[FEATURE_COLS].copy() if all(c in X.columns for c in FEATURE_COLS) else X.copy()

        if "year" in X.columns:
            years = sorted(X["year"].unique())
            if len(years) > 1:
                train_years = years[:-1]
                test_year = years[-1]
                train_idx = X["year"].isin(train_years)
                test_idx = X["year"] == test_year
                X_train, X_test = X_feat[train_idx], X_feat[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X_feat, y, test_size=0.25, random_state=42
                )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_feat, y, test_size=0.25, random_state=42
            )

        self.rf.fit(X_train, y_train)
        self._tune_xgb(X_train, y_train)

        y_rf = self.rf.predict(X_test)
        y_xgb = self.xgb.predict(X_test)
        y_ens = np.argmax(self._ensemble_proba(X_test), axis=1)

        self.rf_accuracy_ = accuracy_score(y_test, y_rf)
        self.xgb_accuracy_ = accuracy_score(y_test, y_xgb)
        self.ensemble_accuracy_ = accuracy_score(y_test, y_ens)

        self.rf_brier_ = self._compute_multiclass_brier(y_test, self.rf.predict_proba(X_test))
        self.xgb_brier_ = self._compute_multiclass_brier(y_test, self.xgb.predict_proba(X_test))
        self.ensemble_brier_ = self._compute_multiclass_brier(y_test, self._ensemble_proba(X_test))

        self.accuracy_ = self.ensemble_accuracy_
        self.brier_ = self.ensemble_brier_

        logger.info("=== Model Comparison ===")
        logger.info("RF       Acc: %.4f  Brier: %.4f", self.rf_accuracy_, self.rf_brier_)
        logger.info("XGB      Acc: %.4f  Brier: %.4f", self.xgb_accuracy_, self.xgb_brier_)
        logger.info("Ensemble Acc: %.4f  Brier: %.4f", self.ensemble_accuracy_, self.ensemble_brier_)

        self._compute_team_stats(X, y)

    def _compute_team_stats(self, X, y):
        team1_cols = [c for c in FEATURE_COLS if c.endswith("_team1")]
        team2_cols = [c for c in FEATURE_COLS if c.endswith("_team2")]
        base_cols = [c.replace("_team1", "").replace("_team2", "") for c in team1_cols]
        base_cols = [c for c in base_cols if c]

        t1_df = X[team1_cols].copy()
        t1_df.columns = base_cols
        t1_df["team"] = X.get("team1", pd.Series([None] * len(X)))
        t2_df = X[team2_cols].copy()
        t2_df.columns = base_cols
        t2_df["team"] = X.get("team2", pd.Series([None] * len(X)))

        all_team_data = pd.concat([t1_df, t2_df], ignore_index=True)
        all_team_data = all_team_data[all_team_data["team"].notna()]

        self._team_stats = all_team_data.groupby("team").mean(numeric_only=True).to_dict(orient="index")
        avg_series = all_team_data.select_dtypes(include=[np.number]).mean()
        self._global_avg = avg_series.to_dict()

    def _feature_vector(self, team1, team2, is_home):
        s1 = self._team_stats.get(team1, self._global_avg)
        s2 = self._team_stats.get(team2, self._global_avg)
        vec = {
            "fifa_rank_team1": s1.get("fifa_rank", self._global_avg.get("fifa_rank", 50)),
            "fifa_rank_team2": s2.get("fifa_rank", self._global_avg.get("fifa_rank", 50)),
            "elo_team1": s1.get("elo", self._global_avg.get("elo", 1850)),
            "elo_team2": s2.get("elo", self._global_avg.get("elo", 1850)),
            "goals_scored_last5_team1": s1.get("goals_scored_last5", 0),
            "goals_scored_last5_team2": s2.get("goals_scored_last5", 0),
            "goals_conceded_last5_team1": s1.get("goals_conceded_last5", 0),
            "goals_conceded_last5_team2": s2.get("goals_conceded_last5", 0),
            "win_rate_last10_team1": s1.get("win_rate_last10", 0),
            "win_rate_last10_team2": s2.get("win_rate_last10", 0),
            "draw_rate_last10_team1": s1.get("draw_rate_last10", 0),
            "draw_rate_last10_team2": s2.get("draw_rate_last10", 0),
            "world_cup_experience_team1": s1.get("world_cup_experience", 0),
            "world_cup_experience_team2": s2.get("world_cup_experience", 0),
            "home_advantage": 1 if is_home else 0,
        }
        return pd.DataFrame([vec])

    def predict_match(self, team1, team2, is_home=False):
        vec = self._feature_vector(team1, team2, is_home)
        proba = self._ensemble_proba(vec)[0]
        return {"win": float(proba[0]), "draw": float(proba[1]), "loss": float(proba[2])}
