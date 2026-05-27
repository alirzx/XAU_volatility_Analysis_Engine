from pathlib import Path
import random
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.losses.huber import HuberLoss
from src.preprocessing.scaling import LeakageSafeScaler
from src.training.artifacts import load_sequence_metadata, save_model_artifact_bundle
from src.training.callbacks import EarlyStopping
from src.training.engine.trainer import Trainer
from src.training.history import save_training_history
from src.utils.config import load_yaml
from src.utils.logger import get_logger


logger = get_logger()


class SingleStreamDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "x": self.x[idx],
            "y": self.y[idx],
        }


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


def train_single_stream_model(
    model_name: str,
    config_path: str,
    model_factory: Callable[[dict], torch.nn.Module],
):
    config = load_yaml(config_path)
    model_cfg = config["model"]
    train_cfg = config["training"]
    path_cfg = config["paths"]

    set_seed(train_cfg["seed"])

    device = torch.device(
        train_cfg["device"]
        if torch.cuda.is_available() and train_cfg["device"] == "cuda"
        else "cpu"
    )

    logger.info("=" * 80)
    logger.info(f"Starting {model_name.upper()} training")
    logger.info("=" * 80)
    logger.info(f"Using device: {device}")

    sequence_dir = Path("data/sequences")
    split_dir = Path("data/splits")

    x = np.load(sequence_dir / "x_5m.npy", mmap_mode="r")
    y = np.load(sequence_dir / "y.npy", mmap_mode="r")
    train_idx = np.load(split_dir / "train_idx.npy")
    val_idx = np.load(split_dir / "val_idx.npy")

    artifact_dir = Path(path_cfg["checkpoint_dir"])
    artifact_dir.mkdir(parents=True, exist_ok=True)

    scaler = LeakageSafeScaler()
    scaler.fit(np.asarray(x[train_idx]))

    x_train = scaler.transform(np.asarray(x[train_idx])).astype(np.float32)
    x_val = scaler.transform(np.asarray(x[val_idx])).astype(np.float32)

    scaler_path = artifact_dir / f"{model_name}_scaler.joblib"
    scaler.save(str(scaler_path))

    train_loader = DataLoader(
        SingleStreamDataset(x_train, np.asarray(y[train_idx])),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        SingleStreamDataset(x_val, np.asarray(y[val_idx])),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    model = model_factory(model_cfg)
    logger.info(model)
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    criterion = HuberLoss()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
    )

    checkpoint_path = Path(path_cfg["checkpoint_dir"]) / path_cfg["checkpoint_name"]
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
            f"{model_name.upper()} epoch={epoch + 1} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
            f"grad_norm={grad_norm:.6f}"
        )

        result = early_stopper.step(
            current_score=val_loss,
            trainer=trainer,
            checkpoint_path=str(checkpoint_path),
            epoch=epoch,
        )

        if result.should_stop:
            break

    save_training_history(history, model_name)

    save_model_artifact_bundle(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        scaler_path=scaler_path,
        config_path=Path(config_path),
        sequence_metadata=load_sequence_metadata(),
        model_type="single",
        training_config=train_cfg,
    )

    logger.info(f"{model_name.upper()} training completed")
