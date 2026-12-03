import soccerdata as sd
import soccerdata.match_history as mh
import pandas as pd
from pathlib import Path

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

# Explicit season strings like "1516" avoid ambiguity: soccerdata reads the
# integer 2021 as the 2020/21 season, which duplicates 2020.
SEASONS = [f"{year % 100:02d}{(year + 1) % 100:02d}" for year in range(2015, 2027)]


def download_league(league, seasons=SEASONS):
    """Download all selected seasons for one league and save them as a CSV."""
    print(f"Downloading {league} ...")
    reader = sd.MatchHistory(leagues=league, seasons=seasons)
    df = reader.read_games().reset_index()

    # Some source CSVs start with a BOM ("\ufeffDiv"), which leaves the league
    # column empty for that season. Each file is a single league, so fill it.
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
            print(f"  failed to download {league}: {e}")

    if all_games:
        all_games = pd.concat(all_games, ignore_index=True)
        filepath = DATA_DIR / "all_matches.csv"
        all_games.to_csv(filepath, index=False)
        print()
        print(f"Saved {all_games.shape[0]} games to {filepath}")
        print(all_games["season"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
