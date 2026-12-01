from pathlib import Path

import torch
from torch import nn

from neural_networks import (
    prepare_data,
    build_mlp,
    train_model,
    plot_learning_curves,
    save_results
)

def run_experiment(config):
    experiment_name = (
        f"{config['model']}"
        f"_l2_{config['weight_decay']}"
        f"_dropout_{config['dropout']}"
        f"_seed_{config['seed']}"
    )

    output_dir = Path("results") / experiment_name
    if output_dir.exists():
        print(f"Skipping existing experiment: {experiment_name}")
        return None
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"\nRunning experiment: {experiment_name}")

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

    return best_results

def main():
    default_config = {
        "model": "mlp",
        "seed": 42,
        "input_size": 1004,
        "hidden_sizes": [128, 64],
        "dropout": 0.0,
        "learning_rate": 0.001,
        "weight_decay": 0.0,
        "batch_size": 64,
        "num_epochs": 20,
        "patience": 3
    }

    regularization_settings = [
        (0.0, 0.0),
        (0.001, 0.0),
        (0.0, 0.2),
        (0.001, 0.3)
    ]

    seeds = [42, 43, 44]

    for weight_decay, dropout in regularization_settings:
        for seed in seeds:
            config = {
                **default_config,
                "weight_decay": weight_decay,
                "dropout": dropout,
                "seed": seed
            }

            best_results = run_experiment(config)

            if best_results is not None:
                print(best_results)


if __name__ == "__main__":
    main()