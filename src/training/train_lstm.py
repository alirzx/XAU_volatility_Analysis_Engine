from pathlib import Path
import random
import os
import sys
import gc

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from src.models.deep_learning.lstm_model import LSTMModel
from src.models.losses.huber import HuberLoss
from src.training.engine.trainer import Trainer
from src.utils.config import load_yaml
from src.utils.logger import get_logger


from src.training.callbacks import EarlyStopping

logger = get_logger()

CONFIG_PATH = "src/models/lstm.yaml"


# =========================================================
# SEED
# =========================================================
def set_seed(seed: int):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================================================
# DATASET
# =========================================================
class LSTMDataset(Dataset):

    def __init__(self, x, y):

        self.x = torch.tensor(x, dtype=torch.float32)

        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):

        return len(self.y)

    def __getitem__(self, idx):

        return {
            "x": self.x[idx],
            "y": self.y[idx],
        }


# =========================================================
# LOAD DATA
# =========================================================
def load_data():

    base = Path("data/sequences")

    x = np.load(base / "x_5m.npy")

    y = np.load(base / "y.npy")

    logger.info(f"x shape: {x.shape}")
    logger.info(f"y shape: {y.shape}")

    return x, y


def load_splits():

    base = Path("data/splits")

    train_idx = np.load(base / "train_idx.npy")

    val_idx = np.load(base / "val_idx.npy")

    logger.info(f"train samples: {len(train_idx)}")
    logger.info(f"val samples: {len(val_idx)}")

    return train_idx, val_idx


def safe_shutdown():
    try:
        logger.info("Cleaning up LSTM training resources")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        gc.collect()

    except Exception as e:
        logger.warning(f"Safe shutdown warning: {e}")

# =========================================================
# MAIN
# =========================================================
def main():

    config = load_yaml(CONFIG_PATH)

    model_cfg = config["model"]

    train_cfg = config["training"]

    path_cfg = config["paths"]

    # -----------------------------------------------------
    # REPRODUCIBILITY
    # -----------------------------------------------------
    set_seed(train_cfg["seed"])

    # -----------------------------------------------------
    # DEVICE
    # -----------------------------------------------------
    device = (
        "cuda"
        if torch.cuda.is_available()
        and train_cfg["device"] == "cuda"
        else "cpu"
    )

    logger.info(f"Using device: {device}")

    # -----------------------------------------------------
    # DATA
    # -----------------------------------------------------
    x, y = load_data()

    train_idx, val_idx = load_splits()

    train_ds = LSTMDataset(
        x[train_idx],
        y[train_idx],
    )

    val_ds = LSTMDataset(
        x[val_idx],
        y[val_idx],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        pin_memory=True,
    )

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------
    model = LSTMModel(
        input_dim=model_cfg["input_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        output_dim=model_cfg["output_dim"],
    )

    logger.info(model)

    total_params = sum(p.numel() for p in model.parameters())

    logger.info(f"Total parameters: {total_params:,}")

    # -----------------------------------------------------
    # OPTIMIZER
    # -----------------------------------------------------
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    # -----------------------------------------------------
    # SCHEDULER
    # -----------------------------------------------------
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=train_cfg["scheduler"]["factor"],
        patience=train_cfg["scheduler"]["patience"],
    )

    # -----------------------------------------------------
    # LOSS
    # -----------------------------------------------------
    criterion = HuberLoss()

    # -----------------------------------------------------
    # TRAINER
    # -----------------------------------------------------
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
    )

    # -----------------------------------------------------
    # TRAIN LOOP
    # -----------------------------------------------------

    epochs = train_cfg["epochs"]

    checkpoint_path = (
        Path(path_cfg["checkpoint_dir"])
        / path_cfg["checkpoint_name"]
    )

    early_stopper = EarlyStopping(
        patience=train_cfg["patience"],
        mode="min",
        min_delta=0.0,
        verbose=True,
        logger=logger,
    )

    logger.info("=" * 70)
    logger.info("Starting LSTM training")
    logger.info("=" * 70)

    for epoch in range(epochs):

        train_loss, grad_norm = trainer.train_epoch(train_loader)

        val_loss = trainer.validate(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]

        logger.info("=" * 70)
        logger.info(f"Epoch {epoch + 1}/{epochs}")
        logger.info(f"Train Loss : {train_loss:.6f}")
        logger.info(f"Val Loss   : {val_loss:.6f}")
        logger.info(f"Grad Norm  : {grad_norm:.6f}")
        logger.info(f"LR         : {current_lr:.8f}")
        logger.info("=" * 70)

        result = early_stopper.step(
            current_score=val_loss,
            trainer=trainer,
            checkpoint_path=str(checkpoint_path),
            epoch=epoch,
        )

        if result.should_stop:

            logger.warning("Early stopping triggered")

            break

    logger.info("LSTM training completed successfully")


if __name__ == "__main__":
    try:
        main()
        safe_shutdown()

        # Windows/PyTorch CUDA native teardown workaround.
        # Training already completed and checkpoint is already saved.
        if os.name == "nt":
            os._exit(0)

        sys.exit(0)

    except Exception:
        logger.exception("LSTM training failed")
        safe_shutdown()
        sys.exit(1)