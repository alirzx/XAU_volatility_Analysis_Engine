from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.deep_learning.lstm_model import LSTMModel
from src.models.losses.huber import HuberLoss
from src.sequence.datasets.volatility_dataset import VolatilityDataset
from src.training.engine.trainer import Trainer


def main():
    train_data = torch.load(
        "data/sequences/train_dataset.pt"
    )

    val_data = torch.load(
        "data/sequences/val_dataset.pt"
    )

    train_dataset = VolatilityDataset(train_data)
    val_dataset = VolatilityDataset(val_data)

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
    )

    model = LSTMModel(
        input_dim=train_data["x_5m"].shape[-1],
        hidden_dim=128,
        num_layers=2,
        dropout=0.2,
        output_dim=1,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    criterion = HuberLoss()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    best_loss = float("inf")

    for epoch in range(50):
        train_loss = trainer.train_epoch(train_loader)
        val_loss = trainer.validate(val_loader)

        print(
            f"Epoch {epoch + 1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            trainer.save_checkpoint(
                "models/checkpoints/lstm_best.pt"
            )


if __name__ == "__main__":
    main()