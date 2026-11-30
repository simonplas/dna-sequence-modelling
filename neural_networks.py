from data import load_data, split_data
from features import one_hot_features

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

torch.manual_seed(42)


# DATA PREPARATION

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
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False
)


# MODEL

model = nn.Sequential(
    nn.Linear(1004, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

loss_fn = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)


# TRAINING AND VALIDATION

train_losses = []
val_losses = []
val_accuracies = []
val_aucs = []

best_val_auc = 0.0
best_epoch = 0
patience = 3
epochs_without_improvement = 0
num_epochs = 20

for epoch in range(num_epochs):

    # TRAINING

    model.train()
    total_train_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        logits = model(X_batch).squeeze(-1)
        loss = loss_fn(logits, y_batch)

        loss.backward()
        optimizer.step()

        total_train_loss += loss.item() * len(y_batch)

    train_loss = total_train_loss / len(train_dataset)

    # VALIDATION

    model.eval()
    total_val_loss = 0.0
    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            logits = model(X_batch).squeeze(-1)
            loss = loss_fn(logits, y_batch)

            total_val_loss += loss.item() * len(y_batch)

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(probabilities)
            all_labels.append(y_batch)

    val_loss = total_val_loss / len(val_dataset)

    # METRICS

    all_probabilities = torch.cat(all_probabilities)
    all_labels = torch.cat(all_labels)

    predictions = (all_probabilities >= 0.5).float()

    val_accuracy = accuracy_score(
        all_labels.numpy(),
        predictions.numpy()
    )

    val_auc = roc_auc_score(
        all_labels.numpy(),
        all_probabilities.numpy()
    )

    # CHECKPOINTING AND EARLY STOPPING

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            "best_mlp_l2.pt"
        )
    else:
        epochs_without_improvement += 1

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
    torch.load("best_mlp_l2.pt", weights_only=True)
)

print("Best epoch:", best_epoch)
print("Best validation AUROC:", best_val_auc)


# LEARNING CURVES

epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_losses, label="Training loss")
plt.plot(epochs, val_losses, label="Validation loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MLP Training and Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("mlp_loss.png", dpi=150)
plt.show()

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
plt.savefig("mlp_accuracy.png", dpi=150)
plt.show()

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
plt.savefig("mlp_auroc.png", dpi=150)
plt.show()