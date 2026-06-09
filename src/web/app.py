import json
import os
import logging
import joblib
import pandas as pd
from flask import Flask, jsonify, request, render_template

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = os.environ.get("ENSEMBLE_MODEL_PATH", "models/ensemble.pkl")
DEFAULT_FEATURES_PATH = os.environ.get("FEATURES_CSV", "data/processed/features.csv")


def create_app(model_path=None, features_path=None):
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    if features_path is None:
        features_path = DEFAULT_FEATURES_PATH

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")

    predictor = joblib.load(model_path)
    teams = sorted(predictor._team_stats.keys()) if predictor._team_stats else []

    h2h_df = None
    if os.path.exists(features_path):
        h2h_df = pd.read_csv(features_path)
        logger.info("Loaded %d H2H rows from %s", len(h2h_df), features_path)

    app = Flask(__name__)
    app.config["predictor"] = predictor
    app.config["teams"] = teams
    app.config["h2h_df"] = h2h_df

    @app.route("/")
    def index():
        return render_template("index.html", teams_json=json.dumps(teams))

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok"})

    @app.route("/teams", methods=["GET"])
    def get_teams():
        return jsonify(teams)

    @app.route("/h2h", methods=["GET"])
    def get_h2h():
        t1 = request.args.get("team1")
        t2 = request.args.get("team2")
        df = app.config.get("h2h_df")
        if df is None or not t1 or not t2:
            return jsonify([])
        mask = ((df["team1"] == t1) & (df["team2"] == t2)) | (
            (df["team1"] == t2) & (df["team2"] == t1)
        )
        result = df[mask][["year", "stage", "team1", "team2", "score1", "score2"]].to_dict(
            orient="records"
        )
        return jsonify(result)

    @app.route("/predict", methods=["POST"])
    def predict():
        data = request.get_json(silent=True)
        if not data:
            return jsonify({"error": "Invalid JSON"}), 400

        team1 = data.get("team1")
        team2 = data.get("team2")
        is_home = data.get("is_home", False)

        if not team1 or not team2:
            return jsonify({"error": "team1 and team2 are required"}), 400

        predictor = app.config.get("predictor")
        if predictor is None:
            return jsonify({"error": "Model not loaded"}), 500

        try:
            result = predictor.predict_match(team1, team2, is_home)
            return jsonify(result)
        except Exception as e:
            logger.exception("Prediction failed")
            return jsonify({"error": str(e)}), 500

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
