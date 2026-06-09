import pytest
import pandas as pd
from unittest.mock import patch, MagicMock
from src.data.scraper import WorldCupScraper


@pytest.fixture
def mock_html():
    en = "\u2013"
    return f"""<html><body>
<div class="mw-heading mw-heading2"><h2 id="Group_stage">Group stage</h2></div>
<figure></figure>
<div class="mw-heading mw-heading3"><h3><span id="Group_A">Group A</span></h3></div>
<table class="wikitable">
<tbody>
<tr><th>Pos</th><th>Team</th><th>Pts</th></tr>
<tr><td>1</td><td>Netherlands</td><td>7</td></tr>
</tbody></table>
<table>
<tbody>
<tr><td colspan="4"> </td></tr>
<tr><td>20 November 2022</td></tr>
<tr><td>Qatar</td><td>0{en}2</td><td>Ecuador</td><td>Al Bayt Stadium</td></tr>
<tr><td>21 November 2022</td></tr>
<tr><td>Senegal</td><td>0{en}2</td><td>Netherlands</td><td>Al Thumama Stadium</td></tr>
</tbody></table>
<div class="mw-heading mw-heading3"><h3><span id="Group_B">Group B</span></h3></div>
<table class="wikitable">
<tbody>
<tr><th>Pos</th><th>Team</th><th>Pts</th></tr></tbody></table>
<table>
<tbody>
<tr><td colspan="4"> </td></tr>
<tr><td>21 November 2022</td></tr>
<tr><td>England</td><td>6{en}2</td><td>Iran</td><td>Khalifa Stadium</td></tr>
<tr><td>United States</td><td>1{en}1</td><td>Wales</td><td>Ahmad Bin Ali Stadium</td></tr>
</tbody></table>
<div class="mw-heading mw-heading2"><h2 id="Knockout_stage">Knockout stage</h2></div>
<div class="mw-heading mw-heading3"><h3><span id="Bracket">Bracket</span></h3></div>
<table>
<tbody>
<tr><th></th><th>Round of 16</th><th></th><th>Quarter-finals</th><th></th><th>Semi-finals</th><th></th><th>Final</th></tr>
<tr><td></td><td>3 December</td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
<tr><td></td><td>Netherlands</td><td>3</td></tr>
<tr><td></td><td></td><td></td><td>9 December</td></tr>
<tr><td></td><td>United States</td><td>1</td></tr>
<tr><td></td><td></td><td>Netherlands</td><td>2 (3)</td></tr>
<tr><td></td><td>Argentina</td><td>2</td></tr>
<tr><td></td><td></td><td></td><td></td><td></td><td>13 December</td></tr>
<tr><td></td><td>Australia</td><td>1</td></tr>
<tr><td></td><td></td><td>Argentina</td><td>2 (4)</td></tr>
<tr><td></td><td></td><td></td><td></td><td>Argentina</td><td>3</td></tr>
<tr><td></td><td></td><td></td><td></td><td></td><td>18 December</td></tr>
<tr><td></td><td></td><td></td><td></td><td>Croatia</td><td>0</td></tr>
<tr><td></td><td></td><td></td><td></td><td></td><td>Argentina (p)</td><td>3 (4)</td></tr>
<tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td>France</td><td>3 (2)</td></tr>
</tbody></table>
<div class="mw-heading mw-heading3"><h3><span id="Match_for_third_place">Match for third place</span></h3></div>
<p>Croatia 2{en}1 Morocco</p>
</body></html>
"""


@pytest.fixture
def scraper():
    return WorldCupScraper()


class TestWorldCupScraper:
    def test_scrape_tournament_returns_dataframe(self, scraper, mock_html):
        with patch.object(scraper, "_fetch_page", return_value=mock_html):
            df = scraper.scrape_tournament(2022)
            assert isinstance(df, pd.DataFrame)
            expected_cols = {"year", "date", "team1", "team2", "score1", "score2", "stage"}
            assert expected_cols.issubset(set(df.columns))

    def test_scrape_tournament_includes_matches(self, scraper, mock_html):
        with patch.object(scraper, "_fetch_page", return_value=mock_html):
            df = scraper.scrape_tournament(2022)
            assert len(df) > 0
            assert df.iloc[0]["team1"] == "Qatar"
            assert df.iloc[0]["team2"] == "Ecuador"
            assert df.iloc[0]["score1"] == 0
            assert df.iloc[0]["score2"] == 2
            assert df.iloc[0]["stage"] == "Group A"

    def test_scrape_tournament_has_all_groups(self, scraper, mock_html):
        with patch.object(scraper, "_fetch_page", return_value=mock_html):
            df = scraper.scrape_tournament(2022)
            groups = df[df["stage"].str.startswith("Group ")]["stage"].unique()
            assert "Group A" in groups
            assert "Group B" in groups

    def test_scrape_tournament_year_column(self, scraper, mock_html):
        with patch.object(scraper, "_fetch_page", return_value=mock_html):
            df = scraper.scrape_tournament(2022)
            assert (df["year"] == 2022).all()

    def test_scrape_tournament_error_handling(self, scraper):
        scraper._fetch_page = MagicMock(side_effect=Exception("HTTP error"))
        with pytest.raises(RuntimeError, match="Failed to scrape tournament 2022"):
            scraper.scrape_tournament(2022)

    def test_scrape_multiple_years(self, scraper, mock_html):
        with patch.object(scraper, "_fetch_page", return_value=mock_html):
            df = scraper.scrape_multiple([2010, 2014])
            assert len(df) > 0
            assert sorted(df["year"].unique()) == [2010, 2014]
