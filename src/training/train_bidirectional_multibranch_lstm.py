from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.scalers.rubost_scaler_pipeline import MultiTimeframeScalerPipeline
from src.models.deep_learning.bidirectional_multibranch_lstm import (
    BidirectionalMultiBranchLSTM,
)
from src.models.losses.huber import HuberLoss
from src.training.artifacts import load_sequence_metadata, save_model_artifact_bundle
from src.training.callbacks import EarlyStopping
from src.training.datasets.multi_timeframe_dataset import MultiTimeframeDataset
from src.training.engine.trainer import Trainer
from src.training.history import save_training_history
from src.utils.config import load_yaml
from src.utils.logger import get_logger


logger = get_logger()

MODEL_NAME = "bidirectional_multibranch_lstm"
CONFIG_PATH = "src/models/bidirectional_multibranch_lstm.yaml"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_optimizer(model, train_cfg):
    if train_cfg["optimizer"].lower() == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            weight_decay=train_cfg["weight_decay"],
        )

    raise ValueError(f"Unsupported optimizer: {train_cfg['optimizer']}")


def build_scheduler(optimizer, train_cfg):
    scheduler_cfg = train_cfg["scheduler"]

    if scheduler_cfg["type"].lower() == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=scheduler_cfg["factor"],
            patience=scheduler_cfg["patience"],
        )

    return None


def main():
    config = load_yaml(CONFIG_PATH)
    model_cfg = config["model"]
    train_cfg = config["training"]
    path_cfg = config["paths"]

    set_seed(train_cfg["seed"])

    device = torch.device(
        train_cfg["device"]
        if torch.cuda.is_available() and train_cfg["device"] == "cuda"
        else "cpu"
    )

    sequence_dir = Path("data/sequences")
    split_dir = Path("data/splits")

    x_5m = np.load(sequence_dir / "x_5m.npy", mmap_mode="r")
    x_15m = np.load(sequence_dir / "x_15m.npy", mmap_mode="r")
    x_1h = np.load(sequence_dir / "x_1h.npy", mmap_mode="r")
    y = np.load(sequence_dir / "y.npy", mmap_mode="r")

    train_idx = np.load(split_dir / "train_idx.npy")
    val_idx = np.load(split_dir / "val_idx.npy")

    artifact_dir = Path(path_cfg["checkpoint_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    scaler = MultiTimeframeScalerPipeline()
    scaler.fit(
        np.asarray(x_5m[train_idx]),
        np.asarray(x_15m[train_idx]),
        np.asarray(x_1h[train_idx]),
    )

    x_5m_train = scaler.transform(np.asarray(x_5m[train_idx])).astype(np.float32)
    x_15m_train = scaler.transform(np.asarray(x_15m[train_idx])).astype(np.float32)
    x_1h_train = scaler.transform(np.asarray(x_1h[train_idx])).astype(np.float32)

    x_5m_val = scaler.transform(np.asarray(x_5m[val_idx])).astype(np.float32)
    x_15m_val = scaler.transform(np.asarray(x_15m[val_idx])).astype(np.float32)
    x_1h_val = scaler.transform(np.asarray(x_1h[val_idx])).astype(np.float32)

    scaler_path = artifact_dir / f"{MODEL_NAME}_scaler.joblib"
    scaler.save(str(scaler_path))

    train_loader = DataLoader(
        MultiTimeframeDataset(
            x_5m_train,
            x_15m_train,
            x_1h_train,
            np.asarray(y[train_idx]),
        ),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        MultiTimeframeDataset(
            x_5m_val,
            x_15m_val,
            x_1h_val,
            np.asarray(y[val_idx]),
        ),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = BidirectionalMultiBranchLSTM(
        input_dim=model_cfg["input_dim"],
        hidden_dim=model_cfg["hidden_dim"],
        fusion_dim=model_cfg["fusion_dim"],
        dropout=model_cfg["dropout"],
    )

    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=HuberLoss(),
        device=device,
        scheduler=scheduler,
    )

    checkpoint_path = artifact_dir / path_cfg["checkpoint_name"]
    early_stopper = EarlyStopping(
        patience=train_cfg["patience"],
        mode="min",
        min_delta=0.0,
        verbose=True,
        logger=logger,
    )

    history = []

    for epoch in range(train_cfg["epochs"]):
        train_loss, grad_norm = trainer.train_epoch(train_loader)
        val_loss = trainer.validate(val_loader)

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "grad_norm": grad_norm,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        logger.info(
            f"{MODEL_NAME} epoch={epoch + 1} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f}"
        )

        result = early_stopper.step(
            current_score=val_loss,
            trainer=trainer,
            checkpoint_path=str(checkpoint_path),
            epoch=epoch,
        )

        if result.should_stop:
            break

    save_training_history(history, MODEL_NAME)

    save_model_artifact_bundle(
        model_name=MODEL_NAME,
        checkpoint_path=checkpoint_path,
        scaler_path=scaler_path,
        config_path=Path(CONFIG_PATH),
        sequence_metadata=load_sequence_metadata(),
        model_type="multi",
        training_config=train_cfg,
    )


if __name__ == "__main__":
    main()
