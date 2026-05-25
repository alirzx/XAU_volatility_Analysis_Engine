from pathlib import Path
import torch
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger()


class Trainer:

    def __init__(self, model, optimizer, criterion, device, scheduler=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler

        logger.info(f"Trainer initialized on device={device}")

    # -----------------------------------------------------
    def _move_to_device(self, batch):
        """
        Safe recursive device transfer
        """
        moved = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                moved[k] = v.to(self.device, non_blocking=True)
            else:
                moved[k] = v
        return moved

    # -----------------------------------------------------
    def _forward(self, batch):

        # MULTI-TIMEFRAME INPUT
        if all(k in batch for k in ["x_5m", "x_15m", "x_1h"]):

            try:
                return self.model(
                    batch["x_5m"],
                    batch["x_15m"],
                    batch["x_1h"],
                )
            except TypeError:
                # fallback: single input model
                return self.model(batch["x_5m"])

        # SINGLE INPUT MODEL
        if "x" in batch:
            return self.model(batch["x"])

        # SAFETY FALLBACK
        return self.model(batch["x_5m"])

    # -----------------------------------------------------
    def train_epoch(self, loader):

        self.model.train()

        total_loss = 0.0
        total_grad_norm = 0.0

        for batch_idx, batch in enumerate(tqdm(loader, desc="Training")):

            batch = self._move_to_device(batch)

            y = batch["y"]

            self.optimizer.zero_grad()

            preds = self._forward(batch)

            preds = preds.view(-1)
            y = y.view(-1)

            loss = self.criterion(preds, y)

            loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0,
            )

            self.optimizer.step()

            total_loss += loss.item()
            total_grad_norm += float(grad_norm)

            if batch_idx == 0:
                logger.info("Batch diagnostics (train)")

                for k, v in batch.items():
                    if torch.is_tensor(v):
                        logger.info(f"{k}: {tuple(v.shape)}")

                logger.info(
                    f"target mean={y.mean().item():.6f}, std={y.std().item():.6f}"
                )
                logger.info(
                    f"pred mean={preds.mean().item():.6f}, std={preds.std().item():.6f}"
                )

        return (
            total_loss / len(loader),
            total_grad_norm / len(loader),
        )

    # -----------------------------------------------------
    @torch.no_grad()
    def validate(self, loader):

        self.model.eval()

        total_loss = 0.0

        for batch in loader:

            batch = self._move_to_device(batch)

            y = batch["y"]

            preds = self._forward(batch)

            preds = preds.view(-1)
            y = y.view(-1)

            loss = self.criterion(preds, y)
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if self.scheduler is not None:
            if isinstance(
                self.scheduler,
                torch.optim.lr_scheduler.ReduceLROnPlateau,
            ):
                self.scheduler.step(avg_loss)
            else:
                self.scheduler.step()

        return avg_loss

    # -----------------------------------------------------
    def save_checkpoint(self, path, epoch, val_loss):

        Path(path).parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_loss": val_loss,
            },
            path,
        )

        logger.info(f"Checkpoint saved: {path}")