import re
import pandas as pd
import requests
from bs4 import BeautifulSoup
from io import StringIO


class WorldCupScraper:
    BASE_URL = "https://en.wikipedia.org/wiki/{year}_FIFA_World_Cup"
    HEADERS = {"User-Agent": "WorldCupPredictor/1.0"}

    def _fetch_page(self, year):
        url = self.BASE_URL.format(year=year)
        resp = requests.get(url, headers=self.HEADERS, timeout=15)
        resp.raise_for_status()
        return resp.text

    def _parse_score(self, raw):
        raw = raw.strip().split()[0]
        raw = raw.replace("\u2013", "-").split("-")[0]
        match = re.search(r"\d+", raw)
        return int(match.group()) if match else 0

    def _parse_team(self, raw):
        raw = re.sub(r"\s*\([^)]*\)", "", raw)
        raw = re.sub(r"\s+\d+.*", "", raw).strip()
        return raw

    def _extract_group_matches(self, soup, year):
        records = []
        groups = ["A", "B", "C", "D", "E", "F", "G", "H"]
        for h3 in soup.find_all("h3"):
            text = h3.get_text(strip=True)
            if text in [f"Group {g}" for g in groups]:
                stage = f"Group {text.split()[-1]}"
                heading_div = h3.parent
                sib = heading_div.find_next_sibling()
                match_table = None
                while sib:
                    if sib.name == "table" and sib.find("td"):
                        rows = sib.find_all("tr")
                        has_score = False
                        for row in rows:
                            for td in row.find_all("td"):
                                t = td.get_text(strip=True)
                                if "\u2013" in t:
                                    has_score = True
                                    break
                        if has_score:
                            match_table = sib
                            break
                    if sib.name in ("div",) and "mw-heading" in " ".join(sib.get("class", [])):
                        break
                    sib = sib.find_next_sibling()
                if match_table is None:
                    continue
                current_date = None
                for row in match_table.find_all("tr"):
                    cells = row.find_all(["td", "th"])
                    if len(cells) == 1:
                        txt = cells[0].get_text(strip=True)
                        if txt and re.search(r"\d+\s+\w+\s+\d{4}", txt):
                            current_date = txt
                    elif len(cells) == 4:
                        t1 = cells[0].get_text(strip=True)
                        score_text = cells[1].get_text(strip=True)
                        t2 = cells[2].get_text(strip=True)
                        if "\u2013" in score_text and current_date:
                            parts = score_text.split("\u2013")
                            s1 = self._parse_score(parts[0])
                            s2 = self._parse_score(parts[1])
                            records.append({
                                "year": year,
                                "date": current_date,
                                "team1": t1,
                                "team2": t2,
                                "score1": s1,
                                "score2": s2,
                                "stage": stage,
                            })
        return records

    def _extract_knockout_matches(self, soup, year):
        records = []
        for h2 in soup.find_all("h2"):
            if "Knockout stage" in h2.get_text():
                parent = h2.parent
                sib = parent.find_next_sibling()
                bracket_table = None
                while sib:
                    if sib.name == "div" and "mw-heading3" in " ".join(sib.get("class", [])):
                        h3 = sib.find("h3")
                        if h3 and "Bracket" in h3.get_text():
                            ns = sib.find_next_sibling()
                            while ns and ns.name != "table":
                                ns = ns.find_next_sibling()
                            if ns:
                                bracket_table = ns
                            break
                    sib = sib.find_next_sibling()
                if bracket_table is None:
                    break
                tables = pd.read_html(StringIO(str(bracket_table)))
                if not tables:
                    break
                df = tables[0]

                def is_venue(s):
                    return bool(re.match(r"\d+\s+\w+", s) or "Stadium" in s or "\u2013" in s)

                def is_team_entry(val):
                    if not isinstance(val, str):
                        return False
                    v = val.strip()
                    if not v or len(v) < 3 or is_venue(v):
                        return False
                    if re.match(r"^(Round|Match)", v):
                        return False
                    return bool(re.search(r"[a-zA-Z]{3,}", v))

                # Extract unique (non-consecutive-duplicate) entries for a column pair
                def extract_entries(col):
                    entries = []
                    last = None
                    for _, row in df.iterrows():
                        if col >= len(df.columns):
                            break
                        tv = row.iloc[col]
                        sv = row.iloc[col + 1] if col + 1 < len(df.columns) else None
                        if not (isinstance(tv, str) and isinstance(sv, (str, int, float))):
                            continue
                        ts = tv.strip()
                        ss = str(sv).strip()
                        if not is_team_entry(ts) or not ss:
                            continue
                        if ts == last:
                            continue
                        score_m = re.search(r"\d+", ss)
                        if not score_m:
                            continue
                        team = self._parse_team(ts)
                        if team:
                            entries.append((team, int(score_m.group())))
                            last = ts
                    return entries

                # Each round mapped to its column in the bracket
                rounds_cols = [
                    (1, "Round of 16"),
                    (5, "Quarter-finals"),
                    (9, "Semi-finals"),
                    (13, "Final"),
                ]
                for col, stage in rounds_cols:
                    entries = extract_entries(col)
                    if stage == "Final":
                        final_entries = []
                        for _, row in df.iterrows():
                            tv_check = row.iloc[col] if col < len(df.columns) else None
                            if isinstance(tv_check, str) and "third" in str(tv_check).lower():
                                break
                            tv = row.iloc[col] if col < len(df.columns) else None
                            sv = row.iloc[col + 1] if col + 1 < len(df.columns) else None
                            if isinstance(tv, str) and isinstance(sv, (str, int, float)):
                                ts = tv.strip()
                                ss = str(sv).strip()
                                if is_team_entry(ts) and re.search(r"\d+", ss):
                                    team = self._parse_team(ts)
                                    if team:
                                        final_entries.append((team, int(re.search(r"\d+", ss).group())))
                        deduped = []
                        last = None
                        for e in final_entries:
                            if e[0] != last:
                                deduped.append(e)
                                last = e[0]
                        entries = deduped
                    for i in range(0, len(entries) - 1, 2):
                        if i + 1 < len(entries):
                            records.append({
                                "year": year,
                                "date": "",
                                "team1": entries[i][0],
                                "team2": entries[i + 1][0],
                                "score1": entries[i][1],
                                "score2": entries[i + 1][1],
                                "stage": stage,
                            })

                # Third place: entries after "Match for third place" in col 13-14
                third = []
                past_marker = False
                for _, row in df.iterrows():
                    tv = row.iloc[13] if len(df.columns) > 13 else None
                    if isinstance(tv, str) and "third" in tv.lower():
                        past_marker = True
                        continue
                    if past_marker and isinstance(tv, str):
                        sv = row.iloc[14] if len(df.columns) > 14 else None
                        if isinstance(sv, (str, int, float)):
                            ts = tv.strip()
                            ss = str(sv).strip()
                            if is_team_entry(ts) and re.search(r"\d+", ss):
                                team = self._parse_team(ts)
                                if team:
                                    third.append((team, int(re.search(r"\d+", ss).group())))
                # Deduplicate consecutive
                deduped_third = []
                last = None
                for e in third:
                    if e[0] != last:
                        deduped_third.append(e)
                        last = e[0]
                for i in range(0, len(deduped_third) - 1, 2):
                    if i + 1 < len(deduped_third):
                        records.append({
                            "year": year,
                            "date": "",
                            "team1": deduped_third[i][0],
                            "team2": deduped_third[i + 1][0],
                            "score1": deduped_third[i][1],
                            "score2": deduped_third[i + 1][1],
                            "stage": "Third place",
                        })
                break
        return records

    def scrape_tournament(self, year):
        try:
            html = self._fetch_page(year)
        except Exception as e:
            raise RuntimeError(f"Failed to scrape tournament {year}") from e
        soup = BeautifulSoup(html, "html.parser")
        records = self._extract_group_matches(soup, year)
        records += self._extract_knockout_matches(soup, year)
        return pd.DataFrame(records)

    def scrape_multiple(self, years):
        return pd.concat([self.scrape_tournament(y) for y in years], ignore_index=True)
