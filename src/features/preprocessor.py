import pandas as pd
import os


FIFA_RANKINGS = {
    2010: {
        "Spain": 1, "Netherlands": 2, "Brazil": 3, "Germany": 4, "Argentina": 5,
        "England": 6, "Uruguay": 7, "Portugal": 8, "Italy": 9, "Greece": 10,
        "France": 11, "Chile": 12, "Serbia": 13, "Ivory Coast": 14, "Paraguay": 15,
        "Russia": 16, "Switzerland": 17, "Denmark": 18, "Slovakia": 19, "Croatia": 20,
        "Mexico": 21, "Ghana": 22, "United States": 23, "South Korea": 24, "Nigeria": 25,
        "Australia": 26, "Japan": 27, "Algeria": 28, "Cameroon": 29, "Honduras": 30,
        "Slovenia": 31, "New Zealand": 32, "South Africa": 33, "North Korea": 34,
    },
    2014: {
        "Germany": 1, "Argentina": 2, "Netherlands": 3, "Colombia": 4, "Belgium": 5,
        "Brazil": 6, "France": 7, "Spain": 8, "Uruguay": 9, "Switzerland": 10,
        "England": 11, "Chile": 12, "Italy": 13, "Portugal": 14, "Greece": 15,
        "Croatia": 16, "Mexico": 17, "Costa Rica": 18, "United States": 19, "Bosnia": 20,
        "Russia": 21, "Ivory Coast": 22, "Ghana": 23, "Iran": 24, "Japan": 25,
        "Algeria": 26, "Nigeria": 27, "South Korea": 28, "Honduras": 29, "Ecuador": 30,
        "Cameroon": 31, "Australia": 32,
    },
    2018: {
        "France": 1, "Belgium": 2, "Brazil": 3, "Croatia": 4, "England": 5,
        "Portugal": 6, "Uruguay": 7, "Spain": 8, "Argentina": 9, "Denmark": 10,
        "Colombia": 11, "Germany": 12, "Mexico": 13, "Switzerland": 14, "Netherlands": 15,
        "Sweden": 16, "Senegal": 17, "Japan": 18, "Poland": 19, "Russia": 20,
        "South Korea": 21, "Tunisia": 22, "Nigeria": 23, "Iran": 24, "Serbia": 25,
        "Peru": 26, "Costa Rica": 27, "Iceland": 28, "Australia": 29, "Egypt": 30,
        "Saudi Arabia": 31, "Panama": 32,
    },
    2022: {
        "Brazil": 1, "Belgium": 2, "Argentina": 3, "France": 4, "England": 5,
        "Spain": 6, "Netherlands": 7, "Portugal": 8, "Denmark": 9, "Germany": 10,
        "Croatia": 11, "Mexico": 12, "Uruguay": 13, "Switzerland": 14, "United States": 15,
        "Senegal": 16, "Wales": 17, "Iran": 18, "Serbia": 19, "Morocco": 20,
        "Japan": 21, "Poland": 22, "South Korea": 23, "Tunisia": 24, "Costa Rica": 25,
        "Australia": 26, "Canada": 27, "Cameroon": 28, "Ecuador": 29, "Saudi Arabia": 30,
        "Ghana": 31, "Qatar": 32,
    },
}

ELO_RATINGS = {
    2010: {
        "Brazil": 2100, "Spain": 2080, "Netherlands": 2050, "Argentina": 2000,
        "Germany": 1990, "England": 1970, "Portugal": 1960, "France": 1950,
        "Uruguay": 1900, "Italy": 1890, "Croatia": 1880, "Mexico": 1870,
        "Chile": 1860, "United States": 1850, "Serbia": 1840, "Paraguay": 1830,
        "Switzerland": 1820, "Ghana": 1810, "Denmark": 1800, "Slovakia": 1790,
        "Russia": 1780, "Greece": 1770, "Ivory Coast": 1760, "South Korea": 1750,
        "Japan": 1740, "Nigeria": 1730, "Australia": 1720, "Cameroon": 1710,
        "Algeria": 1700, "Honduras": 1690, "Slovenia": 1680, "New Zealand": 1670,
        "South Africa": 1650, "North Korea": 1600,
    },
    2014: {
        "Germany": 2150, "Argentina": 2100, "Netherlands": 2070, "Brazil": 2060,
        "France": 2030, "Spain": 2020, "Belgium": 2000, "Colombia": 1990,
        "Uruguay": 1960, "England": 1950, "Portugal": 1940, "Chile": 1930,
        "Croatia": 1920, "Switzerland": 1910, "Mexico": 1900, "Italy": 1890,
        "Greece": 1880, "United States": 1870, "Costa Rica": 1860, "Russia": 1850,
        "Bosnia": 1840, "Ivory Coast": 1830, "Ghana": 1820, "Iran": 1810,
        "Japan": 1800, "Algeria": 1790, "Nigeria": 1780, "South Korea": 1770,
        "Ecuador": 1760, "Cameroon": 1750, "Honduras": 1740, "Australia": 1730,
    },
    2018: {
        "France": 2150, "Brazil": 2120, "Belgium": 2110, "Croatia": 2080,
        "England": 2060, "Portugal": 2050, "Uruguay": 2040, "Spain": 2030,
        "Argentina": 2020, "Germany": 2010, "Denmark": 2000, "Colombia": 1990,
        "Mexico": 1980, "Netherlands": 1970, "Switzerland": 1960, "Sweden": 1950,
        "Senegal": 1940, "Japan": 1930, "Poland": 1920, "Russia": 1910,
        "South Korea": 1900, "Tunisia": 1890, "Nigeria": 1880, "Iran": 1870,
        "Serbia": 1860, "Peru": 1850, "Costa Rica": 1840, "Iceland": 1830,
        "Australia": 1820, "Egypt": 1810, "Saudi Arabia": 1800, "Panama": 1780,
    },
    2022: {
        "Brazil": 2150, "Argentina": 2130, "France": 2110, "Belgium": 2100,
        "England": 2090, "Netherlands": 2080, "Spain": 2070, "Portugal": 2060,
        "Denmark": 2050, "Germany": 2040, "Croatia": 2030, "Mexico": 2020,
        "Uruguay": 2010, "Switzerland": 2000, "United States": 1990, "Senegal": 1980,
        "Wales": 1970, "Iran": 1960, "Serbia": 1950, "Morocco": 1940,
        "Japan": 1930, "Poland": 1920, "South Korea": 1910, "Tunisia": 1900,
        "Costa Rica": 1890, "Australia": 1880, "Canada": 1870, "Cameroon": 1860,
        "Ecuador": 1850, "Saudi Arabia": 1840, "Ghana": 1830, "Qatar": 1800,
    },
}

HOSTS = {2010: "South Africa", 2014: "Brazil", 2018: "Russia", 2022: "Qatar"}


class WorldCupPreprocessor:
    def __init__(self, data_dir="data/raw"):
        self.data_dir = data_dir

    def _load_year(self, year):
        path = os.path.join(self.data_dir, f"worldcup_{year}.csv")
        return pd.read_csv(path)

    def _lookup(self, table, year, team, default=1500):
        year_table = table.get(year, {})
        return year_table.get(team, default)

    def _compute_features(self, all_matches):
        all_matches = all_matches.copy()
        all_matches["_date_parsed"] = pd.to_datetime(all_matches["date"], format="%d %B %Y", errors="coerce")
        all_matches = all_matches.sort_values(["year", "_date_parsed"]).reset_index(drop=True)
        team_history = {}

        def _get_history(team):
            if team not in team_history:
                team_history[team] = {"goals_for": [], "goals_against": [], "result": []}
            return team_history[team]

        def _avg_last(lst, n):
            recent = lst[-n:] if len(lst) >= n else lst
            return sum(recent) / len(recent) if recent else 0.0

        def _rate_last(results, n, kind):
            recent = results[-n:] if len(results) >= n else results
            if not recent:
                return 0.0
            return sum(1 for r in recent if r == kind) / len(recent)

        rows = []
        for _, match in all_matches.iterrows():
            year = match["year"]
            t1, t2 = match["team1"], match["team2"]

            h1 = _get_history(t1)
            h2 = _get_history(t2)

            host = HOSTS.get(year, "")
            home_adv = 1 if t1 == host else (-1 if t2 == host else 0)

            row = {
                "year": year,
                "date": match["date"],
                "team1": t1,
                "team2": t2,
                "score1": int(match["score1"]),
                "score2": int(match["score2"]),
                "stage": match["stage"],
                "fifa_rank_team1": self._lookup(FIFA_RANKINGS, year, t1, 50),
                "fifa_rank_team2": self._lookup(FIFA_RANKINGS, year, t2, 50),
                "elo_team1": self._lookup(ELO_RATINGS, year, t1, 1700),
                "elo_team2": self._lookup(ELO_RATINGS, year, t2, 1700),
                "goals_scored_last5_team1": _avg_last(h1["goals_for"], 5),
                "goals_scored_last5_team2": _avg_last(h2["goals_for"], 5),
                "goals_conceded_last5_team1": _avg_last(h1["goals_against"], 5),
                "goals_conceded_last5_team2": _avg_last(h2["goals_against"], 5),
                "win_rate_last10_team1": _rate_last(h1["result"], 10, "win"),
                "win_rate_last10_team2": _rate_last(h2["result"], 10, "win"),
                "draw_rate_last10_team1": _rate_last(h1["result"], 10, "draw"),
                "draw_rate_last10_team2": _rate_last(h2["result"], 10, "draw"),
                "world_cup_experience_team1": len(h1["result"]),
                "world_cup_experience_team2": len(h2["result"]),
                "home_advantage": home_adv,
            }
            rows.append(row)

            s1, s2 = int(match["score1"]), int(match["score2"])
            h1["goals_for"].append(s1)
            h1["goals_against"].append(s2)
            h2["goals_for"].append(s2)
            h2["goals_against"].append(s1)
            if s1 > s2:
                h1["result"].append("win")
                h2["result"].append("loss")
            elif s1 < s2:
                h1["result"].append("loss")
                h2["result"].append("win")
            else:
                h1["result"].append("draw")
                h2["result"].append("draw")

        result = pd.DataFrame(rows)
        if "_date_parsed" in result.columns:
            result.drop(columns=["_date_parsed"], inplace=True)
        return result

    def process(self, years=None):
        if years is None:
            years = [2010, 2014, 2018, 2022]
        dfs = [self._load_year(y) for y in years]
        combined = pd.concat(dfs, ignore_index=True)
        return self._compute_features(combined)
