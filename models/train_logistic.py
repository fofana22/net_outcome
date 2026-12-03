import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLASS_NAMES = np.array(["H", "D", "A"])

# fixed settings, only the grid below is tuned
MAX_ITER = 5000

# small grid, scored on validation log loss
GRID_C = [0.01, 0.1, 1.0, 10.0]
GRID_CLASS_WEIGHT = [None, "balanced"]

# differences below this are noise, so prefer stronger shrinkage
TIE_TOLERANCE = 0.0005


def load_split(name, features):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv", parse_dates=["date"])
    X = df[features].values
    y = df["label"].values
    return X, y, df


def fit_model(X, y, C, class_weight):
    # lbfgs is the standard solver for multinomial l2 logistic regression
    model = LogisticRegression(
        C=C,
        penalty="l2",
        class_weight=class_weight,
        solver="lbfgs",
        max_iter=MAX_ITER,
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


def print_top_coefficients(model, features, k=5):
    coef = pd.DataFrame(model.coef_, index=CLASS_NAMES, columns=features)
    print("top positive coefficients per class:")
    for label in CLASS_NAMES:
        top = coef.loc[label].sort_values(ascending=False).head(k)
        pairs = ", ".join(f"{name} {value:+.2f}" for name, value in top.items())
        print(f"  {label}: {pairs}")
    print()


def tune(X_train, y_train, X_val, y_val):
    print(f"{'C':>6} {'class_weight':>13} {'val log loss':>13} {'val acc':>8}")
    results = []

    for C in GRID_C:
        for class_weight in GRID_CLASS_WEIGHT:
            model = fit_model(X_train, y_train, C, class_weight)
            proba = model.predict_proba(X_val)
            pred = proba.argmax(axis=1)

            val_loss = log_loss(y_val, proba)
            val_acc = accuracy_score(y_val, pred)
            label = "None" if class_weight is None else class_weight
            print(f"{C:6g} {label:>13s} {val_loss:13.4f} {val_acc:8.4f}")

            results.append({
                "C": C,
                "class_weight": class_weight,
                "val_log_loss": val_loss,
                "val_accuracy": val_acc,
            })

    print()
    best_loss = min(row["val_log_loss"] for row in results)
    near_best = [row for row in results if row["val_log_loss"] <= best_loss + TIE_TOLERANCE]
    best = min(near_best, key=lambda row: row["C"])
    print(f"lowest val log loss: {best_loss:.4f}")
    print(f"best config: C={best['C']:g}, penalty=l2, "
          f"class_weight={best['class_weight']}, val log loss={best['val_log_loss']:.4f}")
    print()

    return best


def main():
    features = json.loads((PROCESSED_DIR / "scaler.json").read_text())["features"]
    X_train, y_train, train = load_split("train", features)
    X_val, y_val, val = load_split("val", features)
    X_test, y_test, test = load_split("test", features)

    print(f"features: {len(features)}")
    print(f"train rows: {len(train)} | val rows: {len(val)} | test rows: {len(test)}")
    print()

    best = tune(X_train, y_train, X_val, y_val)

    # refit the winning config on train, then look at val and test
    model = fit_model(X_train, y_train, best["C"], best["class_weight"])

    evaluate(model, X_train, y_train, "train")
    evaluate(model, X_val, y_val, "val")
    evaluate(model, X_test, y_test, "test")

    # reference point: predict the train class priors for every match
    prior = np.bincount(y_train, minlength=3) / len(y_train)
    prior_proba = np.tile(prior, (len(y_test), 1))
    print(f"prior baseline test log loss: {log_loss(y_test, prior_proba):.4f}")
    print()

    print_top_coefficients(model, features)


if __name__ == "__main__":
    main()
