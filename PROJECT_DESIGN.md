# Net Outcome - Project Design and Results

## Overview

Net Outcome is an ECE1513 project that forecasts professional football match outcomes as a three-class classification problem: **H** (home win), **D** (draw), **A** (away win).

The project compares three models with the same feature set and evaluation protocol:

- Multinomial logistic regression
- Random Forest
- Feedforward DNN

Bet365 closing odds are used only as an external benchmark. They are **not** used as model features.

## Data

- **Source:** football-data.co.uk, downloaded through `soccerdata`.
- **Leagues:** Premier League, La Liga, Ligue 1, Bundesliga, Serie A.
- **Raw seasons:** 2015/16 through 2026/27.
- **Raw matches:** 20,359 across 5 leagues.
- **Model-ready matches:** 20,241 rows after dropping 118 early rows with insufficient team history.
- **Missing feature values:** 0.

### Class balance

| Class | Label | Count | Share |
|---|---:|---:|---:|
| Home win | H / 0 | 8,927 | 44.10% |
| Draw | D / 1 | 5,067 | 25.03% |
| Away win | A / 2 | 6,247 | 30.86% |

### Train / validation / test / holdout split

The split is time-based to avoid future leakage. 2026/27 is kept as an untouched partial-season holdout.

| Split | Seasons | Rows | Date range |
|---|---|---:|---|
| Train | 2015/16-2021/22 | 12,583 | 2015-08-14 to 2022-05-22 |
| Validation | 2022/23-2023/24 | 3,569 | 2022-08-05 to 2024-06-02 |
| Test | 2024/25-2025/26 | 3,497 | 2024-08-15 to 2026-05-24 |
| Holdout | 2026/27 | 592 | 2026-08-15 to 2026-11-30 |

## Feature Design

The feature table contains **20 numeric features**. All rolling and cumulative features are computed from matches before kickoff to avoid leakage.

### Feature groups

| Group | Features | Count |
|---|---|---:|
| Elo ratings | `elo_home`, `elo_away` | 2 |
| Recent form, 5-game window | `home_ppg_5`, `away_ppg_5`, `home_gf_5`, `away_gf_5`, `home_ga_5`, `away_ga_5` | 6 |
| Recent form, 10-game window | `home_ppg_10`, `away_ppg_10`, `home_gf_10`, `away_gf_10`, `home_ga_10`, `away_ga_10` | 6 |
| Season-to-date stats | `home_matches_played`, `away_matches_played`, `home_points_so_far`, `away_points_so_far`, `home_gd_so_far`, `away_gd_so_far` | 6 |

### Feature definitions

- **Elo:** Team strength rating updated after each match. `elo_home` and `elo_away` are pre-match ratings.
- **PPG:** Points per game in the rolling window (win = 3, draw = 1, loss = 0).
- **GF / GA:** Goals for / goals against in the rolling window.
- **Season-to-date:** Matches played, points accumulated, and goal difference accumulated in the current season before the match.

### Design decisions

- **No bookmaker odds/referee/rest-day features:** avoids market leakage and keeps the model based on team performance history.
- **No league dummies:** tested, no measurable gain; also avoids the dummy-variable trap.
- **No PCA:** 20 features is small relative to ~20k rows; PCA was tested and did not help.
- **No shots/corners:** tested, gain insignificant; goals are already captured by GF/GA/GD/PPG.
- **Early-season rows kept:** simple season stats are used for all games; 118 no-history rows were dropped.
- **StandardScaler:** fit on train only, applied to val/test/holdout, saved in `data/processed/scaler.json`.

## Evaluation Protocol

- **No cross-validation.** Tuning is done on the validation split only.
- **Test is evaluated once** after selecting the final configuration.
- **Holdout (2026/27)** is reserved for a final check after freezing the design.

### Metrics

| Metric | Purpose |
|---|---|
| Log loss | Primary model-selection metric; rewards calibrated probabilities |
| Accuracy | Fraction of exact argmax predictions |
| Macro F1 | Unweighted average F1 across H/D/A; useful for draw sensitivity |
| Brier score | Multiclass mean squared error between probabilities and one-hot truth |
| Confusion matrix | Shows class-wise prediction behavior |

Accuracy formula:

```text
accuracy = (1 / N) * sum(1[pred_i == y_i])
pred_i = argmax(P(H), P(D), P(A))
```

The baseline is the train class prior applied to every test match.

## Models

### 1. Multinomial logistic regression

**Script:** `models/train_logistic.py`

**Final config:**

- `C = 0.1`
- `penalty = L2` (sklearn default)
- `solver = lbfgs`
- `class_weight = None`
- `max_iter = 5000`

**Validation grid:** `C in {0.01, 0.1, 1.0, 10.0}`, `class_weight in {None, balanced}`.  
`class_weight="balanced"` and L1 were tested and not selected.

### 2. Random Forest

**Script:** `models/train_random_forest.py`

**Final config:**

- `n_estimators = 300`
- `max_depth = None`
- `min_samples_leaf = 30`
- `max_features = "sqrt"`
- `class_weight = None`
- `random_state = 42`
- `n_jobs = -1`

**Validation grid:** `max_depth in {None, 12}`, `min_samples_leaf in {1, 5, 10, 20, 30, 40}`, `max_features in {"sqrt", 0.5}`.  
`class_weight="balanced"` consistently worsened log loss and was removed from the final grid.

### 3. DNN

**Script:** `models/train_dnn.py`

**Architecture:** `MatchOutcomeNet(nn.Module)`

- Input: 20 features
- Hidden layer 1: Linear(20, 128) + ReLU + Dropout(0.3)
- Hidden layer 2: Linear(128, 64) + ReLU + Dropout(0.3)
- Output: Linear(64, 3)
- Loss: `CrossEntropyLoss`
- Optimizer: `Adam`, `lr = 3e-4`
- Batch size: 64
- Max epochs: 150
- Early stopping patience: 10 (validation loss)
- Seeds: `[0, 1, 2]`; final probabilities are the mean across the 3 seeded models

**Validation grid:** `hidden in {[64], [128, 64]}`, `dropout in {0.0, 0.2, 0.3}`, `lr in {1e-3, 3e-4}`.

**Implementation note:** Torch 2.2.2 on Intel Mac has a NumPy 2.x C-bridge warning. The DNN avoids the bridge by converting tensors through `.tolist()` and renormalizes float32 softmax outputs before log loss.

## Results

### Main model comparison (test split)

| Model | Log loss | Accuracy | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.9929 | 52.39% | 0.3904 | 0.5922 |
| Random Forest | 0.9983 | 52.24% | 0.3890 | 0.5958 |
| DNN (3-seed ensemble) | 0.9945 | 52.33% | 0.3889 | 0.5933 |
| Prior baseline | 1.0751 | - | - | - |

### Validation results

| Model | Log loss | Accuracy | Macro F1 | Brier |
|---|---:|---:|---:|---:|
| Logistic regression | 0.9802 | 53.12% | 0.3962 | 0.5844 |
| Random Forest | 0.9843 | 53.18% | 0.3963 | 0.5864 |
| DNN (3-seed ensemble) | 0.9804 | 53.24% | 0.3959 | 0.5844 |

### Interpretation

- All three models beat the prior baseline substantially on log loss.
- Model performance is very similar. The DNN and logistic regression are effectively tied; Random Forest is slightly worse on log loss.
- Accuracy is close across all models, so probability quality (log loss/Brier) is the more informative metric.

## Confusion Matrices (test split)

Rows are actual classes, columns are predicted classes.

### Logistic regression

| Actual \ Pred | H | D | A |
|---|---:|---:|---:|
| H | 1229 | 0 | 274 |
| D | 575 | 1 | 306 |
| A | 510 | 0 | 602 |

### Random Forest

| Actual \ Pred | H | D | A |
|---|---:|---:|---:|
| H | 1242 | 0 | 261 |
| D | 592 | 2 | 288 |
| A | 527 | 2 | 583 |

### DNN

| Actual \ Pred | H | D | A |
|---|---:|---:|---:|
| H | 1237 | 0 | 266 |
| D | 587 | 0 | 295 |
| A | 519 | 0 | 593 |

The models almost never predict draws under argmax. This is expected: draws are common in the data (~25%) but rarely have the highest probability.

## Bookmaker Comparison

`models/compare_bookmakers.py` compares model probabilities with normalized B365 closing odds on the same 3,497 test matches. The bookmaker benchmark is local-only and gitignored.

| Predictor | Log loss | Accuracy | Brier | Acc gap vs B365 | Log-loss gap |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.9929 | 52.39% | 0.5922 | -0.94 pp | +0.0206 |
| Random Forest | 0.9983 | 52.24% | 0.5958 | -1.09 pp | +0.0261 |
| DNN (3 seeds) | 0.9945 | 52.33% | 0.5933 | -1.00 pp | +0.0223 |
| B365 closing odds | 0.9722 | 53.33% | 0.5783 | 0.00 | +0.0000 |

Paired log-loss test against B365:

| Model | Mean gap | t-stat | B365 better on |
|---|---:|---:|---:|
| Logistic regression | +0.0206 | 7.55 | 55.2% |
| Random Forest | +0.0261 | 9.13 | 55.7% |
| DNN | +0.0223 | 8.24 | 54.4% |

Notes:

- B365 implied probabilities are normalized by `1 / odds` and rescaled to sum to 1.
- Average B365 overround on the test set is 5.56%.
- The models agree with B365 on about 90% of matches. When they disagree, model accuracy drops sharply.
- Simple blends of model and bookmaker probabilities do not beat B365 alone.

## Draw Prediction Note

Draw prediction is weak under argmax because draws are rarely the top class. A validation-chosen draw threshold can increase draw recall, but it costs accuracy.

Example for logistic regression, rule `predict D if P(D) >= threshold else argmax(H, A)`:

| Threshold | Draw picks | Draw recall | Draw precision | Accuracy | Macro F1 |
|---:|---:|---:|---:|---:|---:|
| Argmax | 1 | 0.1% | 100.0% | 52.39% | 0.3904 |
| 0.30 | 203 | 7.1% | 31.0% | 51.67% | 0.4221 |
| 0.27 | 984 | 30.8% | 27.6% | 47.96% | 0.4517 |

The logistic model made one argmax draw prediction on the test set:

- **Match:** Valladolid vs Leganes, 2024-08-28, La Liga
- **Actual result:** 0-0 draw
- **Model probabilities:** P(H)=0.3436, P(D)=0.3502, P(A)=0.3061
- **B365 normalized probabilities:** P(H)=0.4157, P(D)=0.3187, P(A)=0.2656

This analysis is a report note; it is not committed as a training/evaluation script.

## Repository Layout

```text
net_outcome/
  data/
    raw/                  # untouched soccerdata downloads
    processed/            # features, splits, scaler, loss curve
  models/
    train_logistic.py     # logistic regression training + tuning
    train_random_forest.py
    train_dnn.py
    compare_bookmakers.py # local-only benchmark, gitignored
  scripts/
    download_data.py
    build_features.py
    preprocess.py
  plan.txt
  README.md
  PROJECT_DESIGN.md
```

## Reproduction

Run from the repository root with the repo-local virtual environment.

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/build_features.py
.venv/bin/python scripts/preprocess.py
.venv/bin/python models/train_logistic.py
.venv/bin/python models/train_random_forest.py
.venv/bin/python models/train_dnn.py
```

Optional local bookmaker benchmark:

```bash
.venv/bin/python models/compare_bookmakers.py 2>/dev/null
```

## Limitations and Future Work

- **Draw prediction is weak:** argmax almost never selects draws; draw AUC is only slightly above random.
- **Feature set is limited:** no xG, injuries, lineups, rest days, travel, red cards, or market movement features.
- **No probability calibration layer:** temperature scaling or isotonic calibration could improve log loss/Brier.
- **Single train/val/test split:** useful for temporal realism, but more rolling-origin evaluations would give stronger confidence.
- **Holdout not yet used as final report check:** 2026/27 should be evaluated only after freezing the project design.
- **Bookmaker edge remains:** B365 closing odds are better calibrated and slightly more accurate than all three models.
