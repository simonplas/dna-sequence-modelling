from fsspec import config

from data import load_data, split_data
from features import one_hot_features
from pathlib import Path

import json
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score



# DATA PREPARATION

def prepare_data(batch_size=64):
    df = load_data()
    train, val, test = split_data(df)

    X_train = one_hot_features(train["sequence"])
    X_val = one_hot_features(val["sequence"])

    y_train = train["label"].to_numpy(copy=True)
    y_val = val["label"].to_numpy(copy=True)

    X_train = torch.from_numpy(X_train)
    X_val = torch.from_numpy(X_val)

    y_train = torch.from_numpy(y_train).float()
    y_val = torch.from_numpy(y_val).float()

    X_train_flat = X_train.flatten(start_dim=1)
    X_val_flat = X_val.flatten(start_dim=1)


    # DATASETS AND DATALOADERS

    train_dataset = TensorDataset(X_train_flat, y_train)
    val_dataset = TensorDataset(X_val_flat, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader


# MODEL

def build_mlp(input_size=1004, hidden_sizes=(128, 64), dropout=0.0):
    layers = []
    previous_size = input_size

    for hidden_size in hidden_sizes:
        layers.append(nn.Linear(previous_size, hidden_size))
        layers.append(nn.ReLU())

        if dropout > 0:
            layers.append(nn.Dropout(p=dropout))

        previous_size = hidden_size

    layers.append(nn.Linear(previous_size, 1))

    return nn.Sequential(*layers)


def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_train_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        logits = model(X_batch).squeeze(1)
        loss = criterion(logits, y_batch)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * X_batch.size(0)

    train_loss = total_train_loss / len(train_loader.dataset)

    return train_loss

def evaluate(model, data_loader, loss_fn):
    model.eval()
    total_loss = 0.0
    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            logits = model(X_batch).squeeze(-1)
            loss = loss_fn(logits, y_batch)

            total_loss += loss.item() * len(y_batch)

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(probabilities)
            all_labels.append(y_batch)

    average_loss = total_loss / len(data_loader.dataset)

    all_probabilities = torch.cat(all_probabilities)
    all_labels = torch.cat(all_labels)

    predictions = (all_probabilities >= 0.5).float()

    accuracy = accuracy_score(
        all_labels.numpy(),
        predictions.numpy()
    )

    auc = roc_auc_score(
        all_labels.numpy(),
        all_probabilities.numpy()
    )

    return average_loss, accuracy, auc

def train_model(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    num_epochs=20,
    patience=3,
    checkpoint_path="best_model.pt"
):
    train_losses = []
    val_losses = []
    val_accuracies = []
    val_aucs = []

    best_val_auc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(num_epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            loss_fn,
            optimizer
        )

        val_loss, val_accuracy, val_auc = evaluate(
            model,
            val_loader,
            loss_fn
        )

        # CHECKPOINTING AND EARLY STOPPING

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )
        else:
            epochs_without_improvement += 1

        # RECORD METRICS

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        val_aucs.append(val_auc)

        print(
            f"Epoch {epoch + 1}/{num_epochs}, "
            f"Train loss: {train_loss:.4f}, "
            f"Val loss: {val_loss:.4f}, "
            f"Val accuracy: {val_accuracy:.4f}, "
            f"Val AUROC: {val_auc:.4f}"
        )

        if epochs_without_improvement >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(
        torch.load(checkpoint_path, weights_only=True)
    )

    print("Best epoch:", best_epoch)
    print("Best validation AUROC:", best_val_auc)

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "val_aucs": val_aucs
    }

    best_results = {
        "best_epoch": best_epoch,
        "val_loss": val_losses[best_epoch - 1],
        "val_accuracy": val_accuracies[best_epoch - 1],
        "val_auroc": best_val_auc
    }

    return history, best_results

def plot_learning_curves(history, output_dir, show=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_losses = history["train_losses"]
    val_losses = history["val_losses"]
    val_accuracies = history["val_accuracies"]
    val_aucs = history["val_aucs"]

    epochs = range(1, len(train_losses) + 1)

    # LOSS

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training loss")
    plt.plot(epochs, val_losses, label="Validation loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("MLP Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss.png", dpi=150)

    if show:
        plt.show()

    plt.close()

    # ACCURACY

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_accuracies, label="MLP")

    plt.axhline(
        y=0.84188192,
        linestyle="--",
        label="5-mer logistic regression"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("MLP Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy.png", dpi=150)

    if show:
        plt.show()

    plt.close()

    # AUROC

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, val_aucs, label="MLP")

    plt.axhline(
        y=0.91614632,
        linestyle="--",
        label="5-mer logistic regression"
    )

    plt.xlabel("Epoch")
    plt.ylabel("AUROC")
    plt.title("MLP Validation AUROC")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "auroc.png", dpi=150)

    if show:
        plt.show()

    plt.close()

def save_results(config, history, best_results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # SAVE CONFIGURATION

    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    # SAVE TRAINING HISTORY

    history_df = pd.DataFrame(history)

    history_df.insert(
        0,
        "epoch",
        range(1, len(history_df) + 1)
    )

    history_df.to_csv(
        output_dir / "history.csv",
        index=False
    )

    # SAVE EXPERIMENT SUMMARY

    result = {
        "experiment": output_dir.name,
        **config,
        **best_results
    }

    result_df = pd.DataFrame([result])

    results_path = output_dir.parent / "results.csv"

    result_df.to_csv(
        results_path,
        mode="a",
        header=not results_path.exists(),
        index=False
    )

def main():
    config = {
        "model": "mlp",
        "seed": 42,
        "input_size": 1004,
        "hidden_sizes": [128, 64],
        "dropout": 0.2,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "batch_size": 64,
        "num_epochs": 20,
        "patience": 3
    }

    output_dir = Path("results/mlp_dropout_0.2_seed_42")
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(config["seed"])

    train_loader, val_loader = prepare_data(
        batch_size=config["batch_size"]
    )

    model = build_mlp(
        input_size=config["input_size"],
        hidden_sizes=config["hidden_sizes"],
        dropout=config["dropout"]
    )

    loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    history, best_results = train_model(
        model,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        num_epochs=config["num_epochs"],
        patience=config["patience"],
        checkpoint_path=output_dir / "model.pt"
    )

    print(best_results)

    plot_learning_curves(
        history,
        output_dir,
        show=False
    )

    save_results(
        config,
        history,
        best_results,
        output_dir
    )


if __name__ == "__main__":
    main()
