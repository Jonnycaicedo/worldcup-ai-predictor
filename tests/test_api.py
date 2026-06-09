import json
import os
import tempfile

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.predictor import WorldCupPredictor
from src.web.app import create_app


@pytest.fixture
def client():
    np.random.seed(0)
    teams = ["Brazil", "Germany", "Argentina", "France"]
    n = 40
    rows = []
    for _ in range(n):
        t1, t2 = np.random.choice(teams, 2, replace=False)
        elo1, elo2 = np.random.uniform(1700, 2100, 2)
        rows.append({
            "fifa_rank_team1": int(np.random.uniform(1, 32)),
            "fifa_rank_team2": int(np.random.uniform(1, 32)),
            "elo_team1": elo1,
            "elo_team2": elo2,
            "goals_scored_last5_team1": np.random.uniform(0, 3),
            "goals_scored_last5_team2": np.random.uniform(0, 3),
            "goals_conceded_last5_team1": np.random.uniform(0, 3),
            "goals_conceded_last5_team2": np.random.uniform(0, 3),
            "win_rate_last10_team1": np.random.uniform(0, 1),
            "win_rate_last10_team2": np.random.uniform(0, 1),
            "draw_rate_last10_team1": np.random.uniform(0, 0.5),
            "draw_rate_last10_team2": np.random.uniform(0, 0.5),
            "world_cup_experience_team1": np.random.randint(0, 10),
            "world_cup_experience_team2": np.random.randint(0, 10),
            "home_advantage": 0,
            "team1": t1,
            "team2": t2,
        })
    X = pd.DataFrame(rows)
    y = np.random.choice([0, 1, 2], n)

    p = WorldCupPredictor()
    p.fit(X, y)

    tmp = tempfile.NamedTemporaryFile(suffix=".pkl", delete=False)
    joblib.dump(p, tmp.name)
    tmp.close()

    app = create_app(model_path=tmp.name)
    with app.test_client() as c:
        yield c

    os.unlink(tmp.name)


class TestHealth:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.get_json() == {"status": "ok"}

    def test_health_method_not_allowed(self, client):
        resp = client.post("/health")
        assert resp.status_code == 405


class TestPredict:
    def test_predict_valid_teams(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({"team1": "Brazil", "team2": "Germany"}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert set(data.keys()) == {"win", "draw", "loss"}
        assert abs(sum(data.values()) - 1.0) < 1e-6

    def test_predict_with_home_advantage(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({"team1": "Brazil", "team2": "Germany", "is_home": True}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert abs(sum(data.values()) - 1.0) < 1e-6

    def test_predict_missing_team1(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({"team2": "Germany"}),
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_predict_missing_team2(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({"team1": "Brazil"}),
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_predict_empty_body(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_predict_invalid_json(self, client):
        resp = client.post(
            "/predict",
            data="not json",
            content_type="application/json",
        )
        assert resp.status_code == 400
        assert "error" in resp.get_json()

    def test_predict_unknown_team(self, client):
        resp = client.post(
            "/predict",
            data=json.dumps({"team1": "Atlantis", "team2": "Germany"}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert abs(sum(data.values()) - 1.0) < 1e-6


class TestModelLoading:
    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            create_app(model_path="nonexistent.pkl")
