"""Ablation for the report: what does seed ensembling (and early stopping) buy the DNN?

Trains the selected DNN configuration with several seeds and reports, on validation and
test, the log loss of
  - each individual network (mean and standard deviation over seeds),
  - ensembles that average the probabilities of the first 1, 3 and 5 networks,
  - an ensemble of networks trained for all MAX_EPOCHS epochs with no early stopping.
It also checks Jensen's inequality: the log loss of an averaged prediction can never exceed
the average log loss of its members, because -log is convex.

Run from the models/ folder after train_dnn.py has produced the processed splits:
    python ablate_ensemble.py
"""
import json
import numpy as np
from sklearn.metrics import log_loss, accuracy_score

import train_dnn as T

HIDDEN = 64          # selected by train_dnn.py on validation log loss
LR = 1e-3
ABLATION_SEEDS = [0, 1, 2, 3, 4]
ENSEMBLE_SIZES = [1, 3, 5]


def ll(y, proba):
    return log_loss(y, proba, labels=[0, 1, 2])


def fit_members(X_train, y_train, X_val, y_val, early_stopping):
    members = []
    for seed in ABLATION_SEEDS:
        model, _, best_epoch, _, _ = T.train_model(
            X_train, y_train, X_val, y_val, HIDDEN, LR, seed, early_stopping=early_stopping)
        members.append((seed, model, best_epoch))
    return members


def report(tag, members, splits):
    """Print individual-member and ensemble metrics for the given trained members."""
    rows = {}
    probas = {name: [T.predict_proba(m, X) for _, m, _ in members] for name, (X, _) in splits.items()}

    for name, (X, y) in splits.items():
        member_ll = [ll(y, p) for p in probas[name]]
        rows[f"{name}_single_mean"] = float(np.mean(member_ll))
        rows[f"{name}_single_sd"] = float(np.std(member_ll, ddof=1))
        for k in ENSEMBLE_SIZES:
            ens = np.mean(probas[name][:k], axis=0)
            rows[f"{name}_ens{k}_logloss"] = float(ll(y, ens))
            rows[f"{name}_ens{k}_acc"] = float(accuracy_score(y, ens.argmax(axis=1)))
            # Jensen: ensemble log loss <= mean member log loss
            assert ll(y, ens) <= np.mean(member_ll[:k]) + 1e-9

    print(f"=== {tag} ===")
    print("stopping epochs (best epoch per seed):", [e for _, _, e in members])
    for name in splits:
        print(f"{name}: single network log loss {rows[f'{name}_single_mean']:.4f} "
              f"+/- {rows[f'{name}_single_sd']:.4f} (mean +/- sd over {len(members)} seeds)")
        for k in ENSEMBLE_SIZES:
            print(f"{name}: {k}-seed ensemble  log loss {rows[f'{name}_ens{k}_logloss']:.4f} | "
                  f"accuracy {rows[f'{name}_ens{k}_acc']:.4f}")
    print()
    return rows


def main():
    features = json.loads((T.PROCESSED_DIR / "scaler.json").read_text())["features"]
    X_train, y_train, _ = T.load_split("train", features)
    X_val, y_val, _ = T.load_split("val", features)
    X_test, y_test, _ = T.load_split("test", features)
    splits = {"val": (X_val, y_val), "test": (X_test, y_test)}

    results = {}
    members = fit_members(X_train, y_train, X_val, y_val, early_stopping=True)
    results["early_stopping"] = report("early stopping (selected setting)", members, splits)

    members = fit_members(X_train, y_train, X_val, y_val, early_stopping=False)
    results["no_early_stopping"] = report(
        f"no early stopping ({T.MAX_EPOCHS} epochs, final weights)", members, splits)

    out = T.PROCESSED_DIR / "ablation_ensemble.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
