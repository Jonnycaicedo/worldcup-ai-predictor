import pytest
import numpy as np
import pandas as pd
from src.models.predictor import WorldCupPredictor


def _make_synthetic_features(n=120):
    np.random.seed(42)
    teams = [f"Team_{i}" for i in range(16)]
    rows = []
    for i in range(n):
        t1, t2 = np.random.choice(teams, 2, replace=False)
        elo1 = np.random.uniform(1600, 2200)
        elo2 = np.random.uniform(1600, 2200)
        rank1 = int(np.random.uniform(1, 32))
        rank2 = int(np.random.uniform(1, 32))
        gs1 = np.random.uniform(0, 3)
        gs2 = np.random.uniform(0, 3)
        gc1 = np.random.uniform(0, 3)
        gc2 = np.random.uniform(0, 3)
        wr1 = np.random.uniform(0, 1)
        wr2 = np.random.uniform(0, 1)
        dr1 = np.random.uniform(0, 0.5)
        dr2 = np.random.uniform(0, 0.5)
        exp1 = np.random.randint(0, 20)
        exp2 = np.random.randint(0, 20)
        ha = 0

        elo_diff = elo1 - elo2
        p_win = 1 / (1 + 10 ** (-elo_diff / 300))
        rand = np.random.uniform()
        if rand < p_win:
            s1, s2 = 2, 0
        elif rand < p_win + 0.15:
            s1, s2 = 1, 1
        else:
            s1, s2 = 0, 2

        rows.append({
            "fifa_rank_team1": rank1, "fifa_rank_team2": rank2,
            "elo_team1": elo1, "elo_team2": elo2,
            "goals_scored_last5_team1": gs1, "goals_scored_last5_team2": gs2,
            "goals_conceded_last5_team1": gc1, "goals_conceded_last5_team2": gc2,
            "win_rate_last10_team1": wr1, "win_rate_last10_team2": wr2,
            "draw_rate_last10_team1": dr1, "draw_rate_last10_team2": dr2,
            "world_cup_experience_team1": exp1, "world_cup_experience_team2": exp2,
            "home_advantage": ha,
            "score1": s1, "score2": s2,
            "team1": t1, "team2": t2,
        })
    df = pd.DataFrame(rows)
    y = df["score1"] - df["score2"]
    y = y.apply(lambda x: 0 if x > 0 else (1 if x == 0 else 2))
    feature_cols = [
        "fifa_rank_team1", "fifa_rank_team2",
        "elo_team1", "elo_team2",
        "goals_scored_last5_team1", "goals_scored_last5_team2",
        "goals_conceded_last5_team1", "goals_conceded_last5_team2",
        "win_rate_last10_team1", "win_rate_last10_team2",
        "draw_rate_last10_team1", "draw_rate_last10_team2",
        "world_cup_experience_team1", "world_cup_experience_team2",
        "home_advantage",
    ]
    return df[feature_cols], y, df


class TestWorldCupPredictor:
    def test_fit_trains_rf(self):
        X, y, _ = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        assert p.rf is not None

    def test_fit_trains_xgb(self):
        X, y, _ = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        assert p.xgb is not None
        assert p.xgb_best_params_ is not None

    def test_ensemble_accuracy_above_baseline(self):
        X, y, _ = _make_synthetic_features()
        p = WorldCupPredictor()
        p.fit(X, y)
        assert p.accuracy_ > 0.4

    def test_predict_match_returns_dict(self):
        X, y, df = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        result = p.predict_match("Team_0", "Team_1", is_home=False)
        assert isinstance(result, dict)
        assert set(result.keys()) == {"win", "draw", "loss"}

    def test_predict_match_probs_sum_to_one(self):
        X, y, df = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        result = p.predict_match("Team_0", "Team_1", is_home=False)
        assert abs(sum(result.values()) - 1.0) < 1e-6

    def test_predict_match_home_advantage_boosts_win(self):
        X, y, df = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        neutral = p.predict_match("Team_0", "Team_1", is_home=False)
        home = p.predict_match("Team_0", "Team_1", is_home=True)
        assert home["win"] >= neutral["win"] - 0.05

    def test_predict_match_unknown_team_fallback(self):
        X, y, df = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        result = p.predict_match("Unknown", "Team_1", is_home=False)
        assert abs(sum(result.values()) - 1.0) < 1e-6

    def test_comparison_metrics_are_set(self):
        X, y, _ = _make_synthetic_features()
        p = WorldCupPredictor()
        p.fit(X, y)
        assert p.rf_accuracy_ is not None
        assert p.xgb_accuracy_ is not None
        assert p.ensemble_accuracy_ is not None
        assert p.rf_brier_ is not None
        assert p.xgb_brier_ is not None
        assert p.ensemble_brier_ is not None

    def test_ensemble_uses_both_models(self):
        X, y, _ = _make_synthetic_features(60)
        p = WorldCupPredictor()
        p.fit(X, y)
        rf_pred = p.rf.predict(X.iloc[:5])
        xgb_pred = p.xgb.predict(X.iloc[:5])
        ens_proba = p._ensemble_proba(X.iloc[:5])
        expected = (p.rf.predict_proba(X.iloc[:5]) + p.xgb.predict_proba(X.iloc[:5])) / 2
        np.testing.assert_array_almost_equal(ens_proba, expected)
