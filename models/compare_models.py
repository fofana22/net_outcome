import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, log_loss
from train_dnn import SEEDS as DNN_SEEDS
from train_dnn import predict_proba as dnn_predict_proba
from train_dnn import train_model as train_dnn
from train_logistic import fit_model as fit_logistic
from train_random_forest import fit_model as fit_random_forest

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_PATH = BASE_DIR / "data" / "raw" / "all_matches.csv"

# settings selected on validation by the three training scripts
LOGISTIC_C = 0.1
LOGISTIC_CLASS_WEIGHT = None
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 30
RF_MAX_FEATURES = "sqrt"
DNN_HIDDEN = 64
DNN_LR = 1e-3

# B365 has complete pre-match odds for every test match
BOOKMAKER = "B365"


def load_features():
    return json.loads((PROCESSED_DIR / "scaler.json").read_text())["features"]


def load_test(features):
    test = pd.read_csv(PROCESSED_DIR / "test.csv", parse_dates=["date"])
    raw = pd.read_csv(RAW_PATH, parse_dates=["date"], low_memory=False)
    odds_cols = [BOOKMAKER + side for side in ("H", "D", "A")]

    raw = raw[["season", "date", "home_team", "away_team"] + odds_cols]
    merged = test.merge(raw, on=["season", "date", "home_team", "away_team"],
                        how="left", validate="one_to_one")

    complete = merged[odds_cols].notna().all(axis=1)
    print(f"test rows: {len(merged)} | complete {BOOKMAKER} odds: {complete.sum()}")
    if not complete.all():
        print(f"dropping {len(merged) - complete.sum()} rows without odds")
        merged = merged[complete].reset_index(drop=True)

    return merged, odds_cols


def implied_probabilities(odds):
    # remove the bookmaker margin so the three probabilities sum to one
    proba = 1.0 / odds
    return proba / proba.sum(axis=1, keepdims=True)


def normalize(proba):
    # float32 model outputs can drift from 1, so renormalize before log loss
    return proba / proba.sum(axis=1, keepdims=True)


def fit_dnn_ensemble(train, val, features):
    # refit the winning DNN config with all seeds, as in train_dnn.py
    X_train = train[features].values.astype(np.float32)
    y_train = train["label"].values
    X_val = val[features].values.astype(np.float32)
    y_val = val["label"].values

    models = []
    for seed in DNN_SEEDS:
        model, _, _, _, _ = train_dnn(X_train, y_train, X_val, y_val,
                                      DNN_HIDDEN, DNN_LR, seed)
        models.append(model)
    return models


def predict_dnn(models, X):
    X = X.astype(np.float32)
    return np.mean([dnn_predict_proba(model, X) for model in models], axis=0)


def print_scores(y, predictors, book_key):
    book_proba = next(proba for key, _, proba in predictors if key == book_key)
    book_acc = accuracy_score(y, book_proba.argmax(axis=1))
    book_loss = log_loss(y, book_proba)

    print(f"{'predictor':22s} {'log loss':>9s} {'accuracy':>9s} "
          f"{'acc gap':>8s} {'loss gap':>9s}")
    for key, name, proba in predictors:
        acc = accuracy_score(y, proba.argmax(axis=1))
        loss = log_loss(y, proba)
        print(f"{name:22s} {loss:9.4f} {acc:9.4f} "
              f"{(acc - book_acc) * 100:+8.2f} {loss - book_loss:+9.4f}")
    print("gaps are model minus bookmaker; negative means the bookmaker is better")
    print()


def print_paired_tests(y, predictors, book_key):
    book_proba = next(proba for key, _, proba in predictors if key == book_key)
    book_loss = -np.log(book_proba[np.arange(len(y)), y])

    print(f"{'predictor':22s} {'mean diff':>10s} {'t-stat':>7s} {'book better':>12s}")
    for key, name, proba in predictors:
        if key == book_key:
            continue
        model_loss = -np.log(proba[np.arange(len(y)), y])
        diff = model_loss - book_loss
        se = diff.std() / np.sqrt(len(diff))
        print(f"{name:22s} {diff.mean():+10.4f} {diff.mean() / se:7.2f} "
              f"{(diff > 0).mean() * 100:11.1f}%")
    print()


def print_breakdown(merged, y, predictors):
    losses = {key: -np.log(proba[np.arange(len(y)), y]) for key, _, proba in predictors}
    frame = merged.assign(**losses)
    short = {"logistic": "logistic", "rf": "RF", "dnn": "DNN", "book": BOOKMAKER}
    keys = [key for key, _, _ in predictors]

    print("mean log loss by league:")
    for league, sub in frame.groupby("league"):
        parts = " | ".join(f"{short[key]} {sub[key].mean():.4f}" for key in keys)
        print(f"  {league:20s} {parts}")
    print()

    print("mean log loss by season:")
    for season, sub in frame.groupby("season"):
        parts = " | ".join(f"{short[key]} {sub[key].mean():.4f}" for key in keys)
        print(f"  {season} {parts}")
    print()


def print_agreement(y, predictors, book_key):
    book_pick = next(proba for key, _, proba in predictors if key == book_key).argmax(axis=1)

    print(f"{'predictor':22s} {'agreement':>9s} {'acc agree':>10s} "
          f"{'acc disagree':>12s} {'n disagree':>10s}")
    for key, name, proba in predictors:
        if key == book_key:
            continue
        pick = proba.argmax(axis=1)
        agree = pick == book_pick
        print(f"{name:22s} {agree.mean() * 100:8.1f}% "
              f"{accuracy_score(y[agree], pick[agree]):10.4f} "
              f"{accuracy_score(y[~agree], pick[~agree]):12.4f} {len(y) - agree.sum():10d}")
    print()


def print_blends(y, predictors, book_key):
    book_proba = next(proba for key, _, proba in predictors if key == book_key)

    print("blending each model with bookmaker probabilities:")
    for key, name, proba in predictors:
        if key == book_key:
            continue
        print(f"  {name}:")
        for weight in [0.1, 0.2, 0.3, 0.5]:
            blend = weight * proba + (1 - weight) * book_proba
            print(f"    {weight:.1f} model + {1 - weight:.1f} book: "
                  f"log loss {log_loss(y, blend):.4f} | "
                  f"accuracy {accuracy_score(y, blend.argmax(axis=1)):.4f}")
    print()


def main():
    features = load_features()
    merged, odds_cols = load_test(features)

    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    val = pd.read_csv(PROCESSED_DIR / "val.csv")

    y = merged["label"].values
    X_test = merged[features].values

    logistic_proba = normalize(fit_logistic(train[features].values, train["label"].values,
                                            LOGISTIC_C,
                                            LOGISTIC_CLASS_WEIGHT).predict_proba(X_test))
    rf_proba = normalize(fit_random_forest(train[features].values, train["label"].values,
                                           RF_MAX_DEPTH, RF_MIN_SAMPLES_LEAF,
                                           RF_MAX_FEATURES).predict_proba(X_test))
    dnn_proba = normalize(predict_dnn(fit_dnn_ensemble(train, val, features), X_test))

    odds = merged[odds_cols].values
    book_proba = implied_probabilities(odds)

    predictors = [
        ("logistic", "logistic regression", logistic_proba),
        ("rf", "random forest", rf_proba),
        ("dnn", "DNN (3 seeds)", dnn_proba),
        ("book", f"{BOOKMAKER} odds", book_proba),
    ]

    print(f"mean bookmaker overround: {((1 / odds).sum(axis=1) - 1).mean() * 100:.2f}%")
    print()

    print_scores(y, predictors, "book")
    print_paired_tests(y, predictors, "book")
    print_breakdown(merged, y, predictors)
    print_agreement(y, predictors, "book")
    print_blends(y, predictors, "book")


if __name__ == "__main__":
    main()
