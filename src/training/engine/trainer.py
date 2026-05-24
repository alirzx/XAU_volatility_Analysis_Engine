from pathlib import Path
import torch
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger()


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device,
        scheduler=None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.scheduler = scheduler

        logger.info(f"Trainer initialized on device={device}")

    # -----------------------------------------------------
    # INPUT ROUTER (KEY FIX)
    # -----------------------------------------------------
    def _forward(self, batch):
        """
        Strict routing for model types
        """

        # MULTI-TIMEFRAME MODELS
        if "x_5m" in batch and "x_15m" in batch and "x_1h" in batch:

            # detect model type by signature
            try:
                return self.model(
                    batch["x_5m"].to(self.device),
                    batch["x_15m"].to(self.device),
                    batch["x_1h"].to(self.device),
                )
            except TypeError:
                # fallback to single-input interpretation
                return self.model(batch["x_5m"].to(self.device))

        # SINGLE INPUT MODEL (LSTM fallback)
        if "x" in batch:
            return self.model(batch["x"].to(self.device))

        # 🧠 NEW SAFE FALLBACK (IMPORTANT )
        # if dataset is multi-input but model is single-input
        return self.model(batch["x_5m"].to(self.device))
    # -----------------------------------------------------
    # TRAIN LOOP
    # -----------------------------------------------------
    def train_epoch(self, loader):
        self.model.train()

        total_loss = 0.0
        total_grad_norm = 0.0

        for batch_idx, batch in enumerate(tqdm(loader, desc="Training")):

            batch = {k: v for k, v in batch.items()}

            # unified target key (FIXED)
            y = batch["y"].to(self.device)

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
            total_grad_norm += grad_norm.item()

            # Debug first batch only
            if batch_idx == 0:
                logger.info("Batch diagnostics (train)")

                for k, v in batch.items():
                    if torch.is_tensor(v):
                        logger.info(f"{k}: {v.shape}")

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
    # VALIDATION LOOP
    # -----------------------------------------------------
    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()

        total_loss = 0.0

        for batch in loader:

            batch = {k: v for k, v in batch.items()}

            y = batch["y"].to(self.device)

            preds = self._forward(batch)

            preds = preds.view(-1)
            y = y.view(-1)

            loss = self.criterion(preds, y)
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(avg_loss)
            else:
                self.scheduler.step()

        return avg_loss

    # -----------------------------------------------------
    # CHECKPOINT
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