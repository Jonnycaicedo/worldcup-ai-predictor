import pytest
import pandas as pd
import tempfile
import os
from src.features.preprocessor import WorldCupPreprocessor


SYNTHETIC_CSV = """\
year,date,team1,team2,score1,score2,stage
2022,20 November 2022,Brazil,Serbia,2,0,Group G
2022,24 November 2022,Switzerland,Cameroon,1,0,Group G
2022,28 November 2022,Cameroon,Serbia,3,3,Group G
2022,28 November 2022,Brazil,Switzerland,1,0,Group G
2022,2 December 2022,Serbia,Switzerland,2,3,Group G
2022,2 December 2022,Cameroon,Brazil,1,0,Group G
"""


@pytest.fixture
def synthetic_csv(tmp_path):
    p = tmp_path / "worldcup_2022.csv"
    p.write_text(SYNTHETIC_CSV)
    return tmp_path


class TestWorldCupPreprocessor:
    def test_process_returns_dataframe(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        assert isinstance(df, pd.DataFrame)

    def test_output_has_expected_columns(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        expected = {
            "fifa_rank_team1", "fifa_rank_team2",
            "elo_team1", "elo_team2",
            "goals_scored_last5_team1", "goals_scored_last5_team2",
            "goals_conceded_last5_team1", "goals_conceded_last5_team2",
            "win_rate_last10_team1", "win_rate_last10_team2",
            "draw_rate_last10_team1", "draw_rate_last10_team2",
            "world_cup_experience_team1", "world_cup_experience_team2",
            "home_advantage",
            "score1", "score2",
        }
        assert expected.issubset(set(df.columns))

    def test_rolling_features_first_match(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        row = df.iloc[0]
        assert row["goals_scored_last5_team1"] == 0.0
        assert row["goals_conceded_last5_team1"] == 0.0
        assert row["goals_scored_last5_team2"] == 0.0
        assert row["goals_conceded_last5_team2"] == 0.0
        assert row["win_rate_last10_team1"] == 0.0
        assert row["draw_rate_last10_team1"] == 0.0

    def test_rolling_features_update(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        row4 = df.iloc[3]
        assert row4["team1"] == "Brazil"
        assert row4["team2"] == "Switzerland"
        assert row4["goals_scored_last5_team1"] == 2.0
        assert row4["goals_conceded_last5_team1"] == 0.0
        assert row4["win_rate_last10_team1"] == 1.0

    def test_fifa_rank_lookup(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        rank = int(df.iloc[0]["fifa_rank_team1"])
        assert rank > 0

    def test_home_advantage_host(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        assert (df["home_advantage"] == 0).all()

    def test_elo_lookup(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        assert df.iloc[0]["elo_team1"] > 0

    def test_world_cup_experience_zero_first_tournament(self, synthetic_csv):
        pp = WorldCupPreprocessor(str(synthetic_csv))
        df = pp.process(years=[2022])
        assert df["world_cup_experience_team1"].iloc[0] == 0
