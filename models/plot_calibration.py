"""Reliability (calibration) diagram: logistic regression vs Bet365 on the test set.

Run from models/ after the three training scripts have written data/processed/:
    python plot_calibration.py
Writes data/processed/calibration_lr_vs_bet365.png and prints the per-class numbers
behind the figure, so the report can quote them.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASS_NAMES = ["Home win", "Draw", "Away win"]
N_BINS = 8  # equal-count bins: draws rarely get high probabilities, so fixed-width bins would be empty


def reliability_points(p, hit, n_bins=N_BINS):
    """Equal-count bins. Returns mean predicted probability and observed frequency per bin."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    mean_p = np.array([p[b].mean() for b in bins])
    freq = np.array([hit[b].mean() for b in bins])
    se = np.array([np.sqrt(f * (1 - f) / len(b)) for f, b in zip(freq, bins)])
    return mean_p, freq, se


def calibration_gap(p, hit, n_bins=N_BINS):
    """Weighted mean |observed - predicted| over equal-count bins (an ECE-style number)."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return sum(len(b) * abs(hit[b].mean() - p[b].mean()) for b in bins) / len(p)


def reliability_figure(y, models, path):
    """models: list of (label, proba[n,3], colour, marker)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=False)
    for k, ax in enumerate(axes):
        hit = (y == k).astype(float)
        lo = min(min(m[1][:, k]) for m in models)
        hi = max(max(m[1][:, k]) for m in models)
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
        for label, proba, colour, marker in models:
            mp, fr, se = reliability_points(proba[:, k], hit)
            ax.errorbar(mp, fr, yerr=se, color=colour, marker=marker, ms=4, lw=1.2,
                        capsize=2, label=label)
        pad = 0.03
        ax.set_xlim(max(0, lo - pad), min(1, hi + pad))
        ax.set_ylim(max(0, lo - pad), min(1, hi + pad))
        ax.set_title(CLASS_NAMES[k], fontsize=10)
        ax.set_xlabel("Predicted probability")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    # imported here so the plotting functions above work without PyTorch installed
    import pandas as pd
    from compare_models import (BOOKMAKER, LOGISTIC_C, LOGISTIC_CLASS_WEIGHT, PROCESSED_DIR,
                                fit_logistic, implied_probabilities, load_features,
                                load_test, normalize)

    features = load_features()
    merged, odds_cols = load_test(features)
    train = pd.read_csv(PROCESSED_DIR / "train.csv")

    y = merged["label"].values
    lr = normalize(fit_logistic(train[features].values, train["label"].values,
                                LOGISTIC_C, LOGISTIC_CLASS_WEIGHT)
                   .predict_proba(merged[features].values))
    book = implied_probabilities(merged[odds_cols].values)

    out = PROCESSED_DIR / "calibration_lr_vs_bet365.png"
    reliability_figure(y, [("Logistic regression", lr, "tab:blue", "o"),
                           (f"{BOOKMAKER} odds", book, "tab:red", "s")], out)
    print(f"saved {out}")
    print("calibration gap (weighted mean |observed - predicted|, equal-count bins):")
    for k, name in enumerate(CLASS_NAMES):
        hit = (y == k).astype(float)
        print(f"  {name:9s} logistic {calibration_gap(lr[:, k], hit):.4f} | "
              f"{BOOKMAKER} {calibration_gap(book[:, k], hit):.4f}")


if __name__ == "__main__":
    main()
