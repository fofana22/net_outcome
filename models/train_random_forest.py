import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLASS_NAMES = np.array(["H", "D", "A"])

# fixed settings, only the grid below is tuned
N_ESTIMATORS = 300
RANDOM_STATE = 42

# small grid, scored on validation log loss
# class_weight="balanced" was tested and consistently worsened log loss, so it is not searched
GRID_MAX_DEPTH = [None, 12]
GRID_MIN_SAMPLES_LEAF = [1, 5, 10, 20, 30, 40]
GRID_MAX_FEATURES = ["sqrt", 0.5]


def load_split(name, features):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv", parse_dates=["date"])
    X = df[features].values
    y = df["label"].values
    return X, y, df


def fit_model(X, y, max_depth, min_samples_leaf, max_features):
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model


def brier_multiclass(y, proba):
    # mean squared error between predicted probabilities and the one-hot truth
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y)), y] = 1
    return np.mean(np.sum((proba - onehot) ** 2, axis=1))


def evaluate(model, X, y, name):
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)

    print(f"{name}:")
    print(f"  log loss : {log_loss(y, proba):.4f}")
    print(f"  accuracy : {accuracy_score(y, pred):.4f}")
    print(f"  macro F1 : {f1_score(y, pred, average='macro'):.4f}")
    print(f"  brier    : {brier_multiclass(y, proba):.4f}")
    print()

    cm = confusion_matrix(y, pred)
    print("  confusion matrix (rows = actual, cols = predicted)")
    print("        " + "".join(f"{c:>8s}" for c in CLASS_NAMES))
    for label, row in zip(CLASS_NAMES, cm):
        print(f"    {label:2s}  " + "".join(f"{v:8d}" for v in row))
    print()

    return proba


def print_top_importances(model, features, k=10):
    importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print(f"top {k} feature importances:")
    for name, value in importance.head(k).items():
        print(f"  {name:22s} {value:.4f}")
    print()


def tune(X_train, y_train, X_val, y_val):
    results = []

    for max_depth in GRID_MAX_DEPTH:
        for min_samples_leaf in GRID_MIN_SAMPLES_LEAF:
            for max_features in GRID_MAX_FEATURES:
                model = fit_model(X_train, y_train, max_depth,
                                  min_samples_leaf, max_features)
                proba = model.predict_proba(X_val)
                pred = proba.argmax(axis=1)

                results.append({
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "max_features": max_features,
                    "val_log_loss": log_loss(y_val, proba),
                    "val_accuracy": accuracy_score(y_val, pred),
                })

    results = sorted(results, key=lambda row: row["val_log_loss"])
    print(f"{'depth':>6} {'leaf':>5} {'features':>9} {'val log loss':>13} {'val acc':>8}")
    for row in results:
        depth = "None" if row["max_depth"] is None else row["max_depth"]
        print(f"{depth:>6} {row['min_samples_leaf']:5d} {row['max_features']:>9} "
              f"{row['val_log_loss']:13.4f} {row['val_accuracy']:8.4f}")

    print()
    best = results[0]
    print(f"best config: max_depth={best['max_depth']}, "
          f"min_samples_leaf={best['min_samples_leaf']}, "
          f"max_features={best['max_features']}, "
          f"val log loss={best['val_log_loss']:.4f}")
    print()

    return best


def main():
    features = json.loads((PROCESSED_DIR / "scaler.json").read_text())["features"]
    X_train, y_train, train = load_split("train", features)
    X_val, y_val, val = load_split("val", features)
    X_test, y_test, test = load_split("test", features)

    print(f"features: {len(features)}")
    print(f"train rows: {len(train)} | val rows: {len(val)} | test rows: {len(test)}")
    print(f"settings: n_estimators={N_ESTIMATORS}, random_state={RANDOM_STATE}")
    print()

    best = tune(X_train, y_train, X_val, y_val)

    # refit the winning config on train, then look at val and test
    model = fit_model(X_train, y_train, best["max_depth"], best["min_samples_leaf"],
                      best["max_features"])

    evaluate(model, X_train, y_train, "train")
    evaluate(model, X_val, y_val, "val")
    evaluate(model, X_test, y_test, "test")

    # reference point: predict the train class priors for every match
    prior = np.bincount(y_train, minlength=3) / len(y_train)
    prior_proba = np.tile(prior, (len(y_test), 1))
    print(f"prior baseline test log loss: {log_loss(y_test, prior_proba):.4f}")
    print()

    print_top_importances(model, features)


if __name__ == "__main__":
    main()
