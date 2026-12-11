import soccerdata as sd
import soccerdata.match_history as mh
import pandas as pd
from pathlib import Path
import warnings
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

mh.MATCH_HISTORY_API = "https://football-data.co.uk"

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"

LEAGUES = [
    "ENG-Premier League",
    "ESP-La Liga",
    "GER-Bundesliga",
    "ITA-Serie A",
    "FRA-Ligue 1",
]

FIRST_SEASON = 2015 # 2015/16
LAST_SEASON = 2026  # 2026/27

def season_code(start_year):
    # football-data writes a season with the last two digits of both years: 2015/16 -> "1516"
    end_year = start_year + 1
    return f"{start_year % 100:02d}{end_year % 100:02d}"

# soccerdata incorrectly labels 2021/2022 season as '2021' so we need to create our own labels
SEASONS = [season_code(year) for year in range(FIRST_SEASON, LAST_SEASON + 1)]

# Download all seasons for one league and save them as a CSV
def download_league(league, seasons=SEASONS):
    reader = sd.MatchHistory(leagues=league, seasons=seasons)
    df = reader.read_games().reset_index()

    # Some source CSVs start with a BOM, which leaves the league column empty for that season
    df["league"] = df["league"].fillna(league)

    filename = league.lower().replace(" ", "_").replace("-", "_") + ".csv"
    filepath = DATA_DIR / filename
    df.to_csv(filepath, index=False)
    print(f"  saved {df.shape[0]} games x {df.shape[1]} columns to {filepath}")
    return df


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_games = []
    for league in LEAGUES:
        try:
            df = download_league(league)
            all_games.append(df)
        except Exception as e:
            print(f"failed to download {league}: {e}")

    if all_games:
        all_games = pd.concat(all_games, ignore_index=True)
        filepath = DATA_DIR / "all_matches.csv"
        all_games.to_csv(filepath, index=False)

if __name__ == "__main__":
    main()
