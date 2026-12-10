import json
import os
import numpy as np
import pandas as pd

# torch 2.2.2 was built for NumPy 1.x, so importing it under NumPy 2 prints a harmless ABI
# warning from numpy's C layer; mute stderr just for the import so script output stays clean
_saved_stderr = os.dup(2)
_null_stderr = os.open(os.devnull, os.O_WRONLY)
os.dup2(_null_stderr, 2)
try:
    import torch
    import torch.nn as nn
finally:
    os.dup2(_saved_stderr, 2)
    os.close(_null_stderr)
    os.close(_saved_stderr)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLASS_NAMES = np.array(["H", "D", "A"])

# fixed settings, only the grid below is tuned
BATCH_SIZE = 64
MAX_EPOCHS = 150
PATIENCE = 10
SEEDS = [0, 1, 2]

# small grid, scored on validation log loss
GRID_HIDDEN = [64, 128]
GRID_LR = [1e-3, 3e-4]


class MatchOutcomeNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(MatchOutcomeNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 3)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def load_split(name, features):
    df = pd.read_csv(PROCESSED_DIR / f"{name}.csv", parse_dates=["date"])
    X = df[features].values.astype(np.float32)
    y = df["label"].values
    return X, y, df


def make_tensor(X, y):
    # torch 2.2 is the last Intel-Mac build and needs NumPy 1.x, so go through lists
    X_tensor = torch.tensor(X.tolist(), dtype=torch.float32)
    y_tensor = torch.tensor(y.tolist(), dtype=torch.long)
    return TensorDataset(X_tensor, y_tensor)


def train_model(X_train, y_train, X_val, y_val, hidden_dim, lr, seed, early_stopping=True):
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader = DataLoader(make_tensor(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_X = torch.tensor(X_val.tolist(), dtype=torch.float32)
    val_y = torch.tensor(y_val.tolist(), dtype=torch.long)

    model = MatchOutcomeNet(X_train.shape[1], hidden_dim)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    train_losses = []
    val_losses = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0

        for x_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_losses.append(running_loss / len(train_loader))

        # check validation loss and keep the best checkpoint
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(val_X), val_y).item()
        val_losses.append(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if early_stopping and stale >= PATIENCE:
                break

    if early_stopping:
        model.load_state_dict(best_state)
    return model, best_loss, best_epoch, train_losses, val_losses


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(torch.tensor(X.tolist(), dtype=torch.float32)), dim=1)
    # float32 softmax rows can drift from 1, so renormalize before log loss
    proba = np.array(proba.tolist())
    return proba / proba.sum(axis=1, keepdims=True)


def plot_losses(train_losses, val_losses, path, title):
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="training loss")
    plt.plot(val_losses, label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("cross-entropy loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"loss curve saved to {path}")
    print()


def evaluate(proba, y, name):
    pred = proba.argmax(axis=1)

    print(f"{name}:")
    print(f"  log loss : {log_loss(y, proba):.4f}")
    print(f"  accuracy : {accuracy_score(y, pred):.4f}")
    print(f"  macro F1 : {f1_score(y, pred, average='macro'):.4f}")
    print()

    cm = confusion_matrix(y, pred)
    print("  confusion matrix (rows = actual, cols = predicted)")
    print("        " + "".join(f"{c:>8s}" for c in CLASS_NAMES))
    for label, row in zip(CLASS_NAMES, cm):
        print(f"    {label:2s}  " + "".join(f"{v:8d}" for v in row))
    print()


def tune(X_train, y_train, X_val, y_val):
    results = []

    for hidden_dim in GRID_HIDDEN:
        for lr in GRID_LR:
            losses, accs, epochs = [], [], []
            for seed in SEEDS:
                model, best_loss, best_epoch, _, _ = train_model(
                    X_train, y_train, X_val, y_val, hidden_dim, lr, seed)
                proba = predict_proba(model, X_val)
                losses.append(log_loss(y_val, proba))
                accs.append(accuracy_score(y_val, proba.argmax(axis=1)))
                epochs.append(best_epoch)

            results.append({
                "hidden": hidden_dim,
                "lr": lr,
                "val_log_loss": np.mean(losses),
                "val_log_loss_std": np.std(losses),
                "val_accuracy": np.mean(accs),
                "best_epoch": int(np.mean(epochs)),
            })

    results = sorted(results, key=lambda row: row["val_log_loss"])
    print(f"{'hidden':>8} {'lr':>8} {'val log loss':>14} {'std':>7} {'val acc':>8} {'epoch':>6}")
    for row in results:
        print(f"{row['hidden']:8d} {row['lr']:8.0e} "
              f"{row['val_log_loss']:14.4f} {row['val_log_loss_std']:7.4f} "
              f"{row['val_accuracy']:8.4f} {row['best_epoch']:6d}")

    print()
    best = results[0]
    print(f"best config: hidden={best['hidden']}, lr={best['lr']:.0e}, "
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
    print(f"settings: batch_size={BATCH_SIZE}, max_epochs={MAX_EPOCHS}, "
          f"patience={PATIENCE}, seeds={SEEDS}")
    print()

    best = tune(X_train, y_train, X_val, y_val)

    # refit the winning config with all seeds and average their probabilities
    models = []
    histories = []
    for seed in SEEDS:
        model, best_loss, best_epoch, train_losses, val_losses = train_model(
            X_train, y_train, X_val, y_val, best["hidden"], best["lr"], seed)
        models.append(model)
        histories.append((best_loss, seed, train_losses, val_losses))

    def ensemble_proba(X):
        return np.mean([predict_proba(model, X) for model in models], axis=0)

    evaluate(ensemble_proba(X_train), y_train, "train (3-seed ensemble)")
    evaluate(ensemble_proba(X_val), y_val, "val (3-seed ensemble)")
    evaluate(ensemble_proba(X_test), y_test, "test (3-seed ensemble)")

    # plot the training curve of the best seed
    best_loss, best_seed, train_losses, val_losses = min(histories, key=lambda item: item[0])
    plot_losses(train_losses, val_losses, PROCESSED_DIR / "dnn_loss_curve.png",
                f"DNN training (seed {best_seed})")

    # reference point: predict the train class priors for every match
    prior = np.bincount(y_train, minlength=3) / len(y_train)
    prior_proba = np.tile(prior, (len(y_test), 1))
    print(f"prior baseline test log loss: {log_loss(y_test, prior_proba):.4f}")
    print()


if __name__ == "__main__":
    main()
