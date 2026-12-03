import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "all_matches.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUT_PATH = PROCESSED_DIR / "features.csv"

# Elo settings
ELO_START = 1500
ELO_K = 20
HOME_ADVANTAGE = 65
SEASON_SHRINK = 1 / 3
ELO_PROMOTED = ELO_START - 80

ID_COLS = [
    "league",
    "season",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
    "label",
]

FEATURE_COLS = [
    "elo_home",
    "elo_away",
    "home_ppg_5",
    "away_ppg_5",
    "home_gf_5",
    "away_gf_5",
    "home_ga_5",
    "away_ga_5",
    "home_ppg_10",
    "away_ppg_10",
    "home_gf_10",
    "away_gf_10",
    "home_ga_10",
    "away_ga_10",
    "home_matches_played",
    "away_matches_played",
    "home_points_so_far",
    "away_points_so_far",
    "home_gd_so_far",
    "away_gd_so_far",
]


def load_matches():
    # keep match info, goals and result; drop odds, referee, xG and the BOM column
    df = pd.read_csv(RAW_PATH, parse_dates=["date"], low_memory=False)
    df = df[["league", "season", "date", "home_team", "away_team", "FTHG", "FTAG", "FTR"]].copy()
    df = df.rename(columns={"FTHG": "home_goals", "FTAG": "away_goals", "FTR": "result"})
    df = df.sort_values("date").reset_index(drop=True)
    return df


def goal_multiplier(goal_diff):
    # bigger wins move the rating more
    if goal_diff <= 1:
        return 1.0
    if goal_diff == 2:
        return 1.5
    return (11 + goal_diff) / 8


def add_elo(df):
    ratings = {}
    last_season = {}
    home_ratings = []
    away_ratings = []
    first_season = df["season"].min()

    for row in df.itertuples(index=False):
        for team in (row.home_team, row.away_team):
            if team not in ratings:
                # teams that appear after the first season are newly promoted
                ratings[team] = ELO_START if row.season == first_season else ELO_PROMOTED
                last_season[team] = row.season
            elif last_season[team] != row.season:
                # shrink toward the mean between seasons
                ratings[team] = ELO_START + (ratings[team] - ELO_START) * (1 - SEASON_SHRINK)
                last_season[team] = row.season

        home_rating = ratings[row.home_team]
        away_rating = ratings[row.away_team]
        home_ratings.append(home_rating)
        away_ratings.append(away_rating)

        expected_home = 1 / (1 + 10 ** (-(home_rating + HOME_ADVANTAGE - away_rating) / 400))
        if row.result == "H":
            home_score = 1.0
        elif row.result == "D":
            home_score = 0.5
        else:
            home_score = 0.0

        margin = abs(row.home_goals - row.away_goals)
        change = ELO_K * goal_multiplier(margin) * (home_score - expected_home)
        ratings[row.home_team] += change
        ratings[row.away_team] -= change

    df["elo_home"] = home_ratings
    df["elo_away"] = away_ratings
    return df


def make_long(df):
    # one row per team per match, so we can group by team
    home = pd.DataFrame({
        "match_id": df.index,
        "season": df["season"].values,
        "date": df["date"].values,
        "team": df["home_team"].values,
        "side": "home",
        "goals_for": df["home_goals"].values,
        "goals_against": df["away_goals"].values,
        "points": df["result"].map({"H": 3, "D": 1, "A": 0}).values,
    })
    away = pd.DataFrame({
        "match_id": df.index,
        "season": df["season"].values,
        "date": df["date"].values,
        "team": df["away_team"].values,
        "side": "away",
        "goals_for": df["away_goals"].values,
        "goals_against": df["home_goals"].values,
        "points": df["result"].map({"H": 0, "D": 1, "A": 3}).values,
    })
    long = pd.concat([home, away], ignore_index=True)
    long = long.sort_values(["team", "date", "match_id"]).reset_index(drop=True)
    return long


def add_team_features(long):
    long["goal_diff"] = long["goals_for"] - long["goals_against"]

    # matches played in the dataset before this one
    long["matches_before"] = long.groupby("team", sort=False).cumcount()

    # rolling form over the last 5 and 10 matches, current match excluded
    for window in (5, 10):
        for stat, name in [("points", "ppg"), ("goals_for", "gf"), ("goals_against", "ga")]:
            long[f"{name}_{window}"] = (
                long.groupby("team", sort=False)[stat]
                .transform(lambda s, w=window: s.shift(1).rolling(w, min_periods=1).mean())
            )

    # season-to-date totals, reset every season
    season_group = long.groupby(["team", "season"], sort=False)
    points_so_far = season_group["points"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    gd_so_far = season_group["goal_diff"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    matches_played = season_group.cumcount()

    long["points_so_far"] = points_so_far
    long["gd_so_far"] = gd_so_far
    long["matches_played"] = matches_played
    return long


def add_match_features(df, long):
    keep = [
        "match_id",
        "side",
        "matches_before",
        "matches_played",
        "ppg_5",
        "gf_5",
        "ga_5",
        "ppg_10",
        "gf_10",
        "ga_10",
        "points_so_far",
        "gd_so_far",
    ]
    table = long[keep].copy()

    home = table[table["side"] == "home"].drop(columns="side").set_index("match_id")
    away = table[table["side"] == "away"].drop(columns="side").set_index("match_id")

    home = home.add_prefix("home_")
    away = away.add_prefix("away_")

    df = df.join(home).join(away)
    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = load_matches()
    print(f"loaded {len(df)} matches")

    df = add_elo(df)
    long = make_long(df)
    long = add_team_features(long)
    df = add_match_features(df, long)

    df["label"] = df["result"].map({"H": 0, "D": 1, "A": 2})

    # drop matches where either team has no history yet
    before = len(df)
    df = df[(df["home_matches_before"] > 0) & (df["away_matches_before"] > 0)]
    df = df.reset_index(drop=True)
    print(f"dropped {before - len(df)} matches with no prior history")

    df = df[ID_COLS + FEATURE_COLS]
    df.to_csv(OUT_PATH, index=False)

    print()
    print(f"saved {len(df)} matches x {len(FEATURE_COLS)} features to {OUT_PATH}")
    print("total columns:", df.shape[1])
    print("missing feature values:", int(df[FEATURE_COLS].isna().sum().sum()))
    print("date sorted:", bool(df["date"].is_monotonic_increasing))
    print()
    print("class balance (%):")
    print((df["result"].value_counts(normalize=True) * 100).round(1).to_string())
    print()
    print("matches per season:")
    print(df.groupby("season").size().to_string())
    print()
    print("elo range:", round(df["elo_home"].min(), 1), "to", round(df["elo_home"].max(), 1))
    print()
    print("leakage check (should be small, not ~1):")
    print("  corr(home_gf_5, home_goals):", round(df["home_gf_5"].corr(df["home_goals"]), 3))
    print("  corr(away_gf_5, away_goals):", round(df["away_gf_5"].corr(df["away_goals"]), 3))


if __name__ == "__main__":
    main()
