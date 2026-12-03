import json
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURES_PATH = PROCESSED_DIR / "features.csv"

# time-based split, whole seasons only
TRAIN_SEASONS = [1516, 1617, 1718, 1819, 1920, 2021, 2122]
VAL_SEASONS = [2223, 2324]
TEST_SEASONS = [2425, 2526]
HOLDOUT_SEASONS = [2627]

SPLITS = {
    "train": TRAIN_SEASONS,
    "val": VAL_SEASONS,
    "test": TEST_SEASONS,
    "holdout": HOLDOUT_SEASONS,
}

META_COLS = [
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


def split_matches(df):
    parts = {name: df[df["season"].isin(seasons)].copy() for name, seasons in SPLITS.items()}
    return parts


def save_scaler(scaler, features, path):
    # keep the exact transform so training can be reproduced
    payload = {
        "features": features,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    }
    path.write_text(json.dumps(payload, indent=2))


def main():
    df = pd.read_csv(FEATURES_PATH, parse_dates=["date"])
    features = [c for c in df.columns if c not in META_COLS]

    assigned = set(sum(SPLITS.values(), []))
    unassigned = sorted(set(df["season"]) - assigned)
    if unassigned:
        raise ValueError(f"seasons not assigned to a split: {unassigned}")

    parts = split_matches(df)

    # fit on train only, then apply the same transform everywhere
    scaler = StandardScaler().fit(parts["train"][features])
    save_scaler(scaler, features, PROCESSED_DIR / "scaler.json")

    print(f"features: {len(features)}")
    print(f"scaler fit on {len(parts['train'])} train rows")
    print()

    for name, part in parts.items():
        scaled = part.copy()
        scaled[features] = scaler.transform(part[features])
        out_path = PROCESSED_DIR / f"{name}.csv"
        scaled.to_csv(out_path, index=False)

        shares = (part["result"].value_counts(normalize=True) * 100).round(1)
        print(f"{name:8s} {len(part):5d} rows  "
              f"H/D/A = {shares.get('H', 0):4.1f} / {shares.get('D', 0):4.1f} / {shares.get('A', 0):4.1f} %")

    print()
    train_scaled = scaler.transform(parts["train"][features])
    print("scaled train mean ~ 0:", abs(train_scaled.mean(axis=0)).max() < 1e-9)
    print("scaled train std  ~ 1:", abs(train_scaled.std(axis=0) - 1).max() < 1e-9)
    print("scaler means match train means:",
          abs(scaler.mean_ - parts["train"][features].mean().values).max() < 1e-9)
    print()
    print(f"saved to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
