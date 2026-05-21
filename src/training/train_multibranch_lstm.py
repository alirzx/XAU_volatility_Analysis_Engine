from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.training.datasets.multi_timeframe_dataset import (
    MultiTimeframeDataset,
)

from src.models.deep_learning.multibranch_lstm import (
    MultiBranchLSTM,
)

from src.models.losses.huber import HuberLoss

from src.training.engine.trainer import Trainer


SEED = 42


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data():

    base = Path("data/sequences")

    x_5m = np.load(base / "x_5m.npy")
    x_15m = np.load(base / "x_15m.npy")
    x_1h = np.load(base / "x_1h.npy")
    y = np.load(base / "y.npy")

    print("\n[INFO] Loaded Data Shapes")
    print(f"x_5m:  {x_5m.shape}")
    print(f"x_15m: {x_15m.shape}")
    print(f"x_1h:  {x_1h.shape}")
    print(f"y:     {y.shape}")

    return x_5m, x_15m, x_1h, y


def load_splits():

    base = Path("data/splits")

    train_idx = np.load(base / "train_idx.npy")
    val_idx = np.load(base / "val_idx.npy")

    return train_idx, val_idx


def train():

    set_seed(SEED)

    x_5m, x_15m, x_1h, y = load_data()

    train_idx, val_idx = load_splits()

    train_ds = MultiTimeframeDataset(
        x_5m[train_idx],
        x_15m[train_idx],
        x_1h[train_idx],
        y[train_idx],
    )

    val_ds = MultiTimeframeDataset(
        x_5m[val_idx],
        x_15m[val_idx],
        x_1h[val_idx],
        y[val_idx],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        pin_memory=True,
    )

    model = MultiBranchLSTM()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )
    )

    loss_fn = HuberLoss()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=loss_fn,
        device=device,
        scheduler=scheduler,
    )

    best_val_loss = float("inf")
    patience = 10
    early_stop_counter = 0

    epochs = 50

    for epoch in range(epochs):

        train_loss, grad_norm = (
            trainer.train_epoch(train_loader)
        )

        val_loss = trainer.validate(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]

        print("\n" + "=" * 60)
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"Train Loss : {train_loss:.6f}")
        print(f"Val Loss   : {val_loss:.6f}")
        print(f"Grad Norm  : {grad_norm:.6f}")
        print(f"LR          : {current_lr:.8f}")
        print("=" * 60)

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            early_stop_counter = 0

            trainer.save_checkpoint(
                path="artifacts/models/best_multibranch_lstm.pt",
                epoch=epoch,
                val_loss=val_loss,
            )

            print(
                f"[INFO] New best model saved "
                f"(val_loss={val_loss:.6f})"
            )

        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:

            print(
                f"[INFO] Early stopping triggered "
                f"after {epoch+1} epochs."
            )

            break


if __name__ == "__main__":
    train()