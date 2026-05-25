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

from src.utils.logger import get_logger
from src.utils.config import load_yaml


from src.training.callbacks import EarlyStopping

logger = get_logger()

# =========================================================
# CONFIG
# =========================================================

CONFIG = load_yaml("src/models/multibranch_lstm.yaml")

MODEL_CONFIG = CONFIG["model"]
TRAIN_CONFIG = CONFIG["training"]
PATH_CONFIG = CONFIG["paths"]

SEED = TRAIN_CONFIG["seed"]


# =========================================================
# SEED
# =========================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================================================
# DATA
# =========================================================

def load_data():

    base = Path("data/sequences")

    x_5m = np.load(base / "x_5m.npy")

    x_15m = np.load(base / "x_15m.npy")

    x_1h = np.load(base / "x_1h.npy")

    y = np.load(base / "y.npy")

    logger.info("Loaded multi-timeframe dataset")

    logger.info(f"x_5m shape : {x_5m.shape}")
    logger.info(f"x_15m shape: {x_15m.shape}")
    logger.info(f"x_1h shape : {x_1h.shape}")
    logger.info(f"y shape    : {y.shape}")

    return x_5m, x_15m, x_1h, y


def load_splits():

    base = Path("data/splits")

    train_idx = np.load(base / "train_idx.npy")

    val_idx = np.load(base / "val_idx.npy")

    logger.info("Loaded chronological splits")

    logger.info(f"train samples: {len(train_idx)}")
    logger.info(f"val samples  : {len(val_idx)}")

    return train_idx, val_idx


# =========================================================
# OPTIMIZER
# =========================================================

def build_optimizer(model):

    optimizer_name = TRAIN_CONFIG["optimizer"].lower()

    if optimizer_name == "adamw":

        return torch.optim.AdamW(
            model.parameters(),
            lr=TRAIN_CONFIG["learning_rate"],
            weight_decay=TRAIN_CONFIG["weight_decay"],
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


# =========================================================
# SCHEDULER
# =========================================================

def build_scheduler(optimizer):

    scheduler_cfg = TRAIN_CONFIG["scheduler"]

    scheduler_type = scheduler_cfg["type"].lower()

    if scheduler_type == "reduce_on_plateau":

        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_cfg["factor"],
            patience=scheduler_cfg["patience"],
        )

    return None


# =========================================================
# LOSS
# =========================================================

def build_loss():

    loss_name = TRAIN_CONFIG["loss"].lower()

    if loss_name == "huber":
        return HuberLoss()

    raise ValueError(f"Unsupported loss: {loss_name}")


# =========================================================
# METRICS
# =========================================================

@torch.no_grad()
def regression_metrics(model, loader, device):

    model.eval()

    preds_all = []
    targets_all = []

    for batch in loader:

        x_5m = batch["x_5m"].to(device)
        x_15m = batch["x_15m"].to(device)
        x_1h = batch["x_1h"].to(device)

        y = batch["y"].to(device)

        preds = model(
            x_5m,
            x_15m,
            x_1h,
        )

        preds_all.append(preds.detach().cpu())

        targets_all.append(y.detach().cpu())

    preds = torch.cat(preds_all)

    targets = torch.cat(targets_all)

    mae = torch.mean(torch.abs(preds - targets)).item()

    mse = torch.mean((preds - targets) ** 2).item()

    rmse = mse ** 0.5

    direction_acc = (
        ((preds[1:] - preds[:-1]) * (targets[1:] - targets[:-1]) > 0)
        .float()
        .mean()
        .item()
    )

    return {
        "mae": mae,
        "rmse": rmse,
        "direction_acc": direction_acc,
        "pred_mean": preds.mean().item(),
        "pred_std": preds.std().item(),
        "target_mean": targets.mean().item(),
        "target_std": targets.std().item(),
    }


# =========================================================
# MAIN
# =========================================================

def train():

    logger.info("=" * 80)
    logger.info("Starting Multi-Branch LSTM training pipeline")
    logger.info("=" * 80)

    set_seed(SEED)

    device = torch.device(
        TRAIN_CONFIG["device"]
        if torch.cuda.is_available()
        else "cpu"
    )

    logger.info(f"Using device: {device}")

    # -----------------------------------------------------
    # DATA
    # -----------------------------------------------------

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
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=False,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=False,
    )

    logger.info("Initialized dataloaders")

    # -----------------------------------------------------
    # MODEL
    # -----------------------------------------------------

    model = MultiBranchLSTM(
        input_dim=MODEL_CONFIG["input_dim"],
        hidden_dim=MODEL_CONFIG["hidden_dim"],
        fusion_dim=MODEL_CONFIG["fusion_dim"],
        dropout=MODEL_CONFIG["dropout"],
    )

    total_params = sum(p.numel() for p in model.parameters())

    logger.info("Initialized Multi-Branch LSTM model")

    logger.info(f"Total parameters: {total_params:,}")

    # -----------------------------------------------------
    # TRAINING COMPONENTS
    # -----------------------------------------------------

    optimizer = build_optimizer(model)

    scheduler = build_scheduler(optimizer)

    criterion = build_loss()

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

    epochs = TRAIN_CONFIG["epochs"]

    checkpoint_path = (
        Path(PATH_CONFIG["checkpoint_dir"])
        / PATH_CONFIG["checkpoint_name"]
    )

    early_stopper = EarlyStopping(
        patience=TRAIN_CONFIG["patience"],
        mode="min",
        min_delta=0.0,
        verbose=True,
        logger=logger,
    )

    for epoch in range(epochs):

        logger.info("")
        logger.info("=" * 80)
        logger.info(f"Epoch {epoch + 1}/{epochs}")
        logger.info("=" * 80)

        train_loss, grad_norm = trainer.train_epoch(train_loader)

        val_loss = trainer.validate(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]

        logger.info(f"Train Loss   : {train_loss:.6f}")
        logger.info(f"Val Loss     : {val_loss:.6f}")
        logger.info(f"Grad Norm    : {grad_norm:.6f}")
        logger.info(f"Learning Rate: {current_lr:.8f}")

        # -------------------------------------------------
        # VALIDATION METRICS
        # -------------------------------------------------

        if (epoch + 1) % 5 == 0:

            metrics = regression_metrics(
                model=model,
                loader=val_loader,
                device=device,
            )

            logger.info("-" * 80)
            logger.info("Validation Metrics")
            logger.info("-" * 80)

            logger.info(f"MAE           : {metrics['mae']:.6f}")
            logger.info(f"RMSE          : {metrics['rmse']:.6f}")
            logger.info(f"Direction Acc : {metrics['direction_acc']:.6f}")

            logger.info(f"Pred Mean     : {metrics['pred_mean']:.6f}")
            logger.info(f"Pred Std      : {metrics['pred_std']:.6f}")

            logger.info(f"Target Mean   : {metrics['target_mean']:.6f}")
            logger.info(f"Target Std    : {metrics['target_std']:.6f}")

       
        # -------------------------------------------------
        # EARLY STOPPING + CHECKPOINTING
        # -------------------------------------------------

        result = early_stopper.step(
            current_score=val_loss,
            trainer=trainer,
            checkpoint_path=str(checkpoint_path),
            epoch=epoch,
        )

        if result.should_stop:

            logger.warning("Early stopping triggered")

            break


    logger.info("=" * 80)
    logger.info("Multi-Branch LSTM training completed")
    logger.info("=" * 80)


if __name__ == "__main__":
    train()