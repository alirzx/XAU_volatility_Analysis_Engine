from pathlib import Path
import torch
from tqdm import tqdm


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

    def train_epoch(self, loader):

        self.model.train()

        total_loss = 0.0
        total_grad_norm = 0.0

        for batch_idx, batch in enumerate(tqdm(loader)):

            x_5m = batch["x_5m"].to(self.device)
            x_15m = batch["x_15m"].to(self.device)
            x_1h = batch["x_1h"].to(self.device)
            y = batch["y"].to(self.device)

            self.optimizer.zero_grad()

            preds = self.model(
                x_5m,
                x_15m,
                x_1h,
            )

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

            # First batch diagnostics
            if batch_idx == 0:

                print("\n[DEBUG] Batch Diagnostics")
                print(f"x_5m shape:  {x_5m.shape}")
                print(f"x_15m shape: {x_15m.shape}")
                print(f"x_1h shape:  {x_1h.shape}")
                print(f"y shape:     {y.shape}")

                print(
                    f"Target stats -> "
                    f"mean={y.mean().item():.6f}, "
                    f"std={y.std().item():.6f}"
                )

                print(
                    f"Prediction stats -> "
                    f"mean={preds.mean().item():.6f}, "
                    f"std={preds.std().item():.6f}"
                )

        avg_loss = total_loss / len(loader)
        avg_grad_norm = total_grad_norm / len(loader)

        return avg_loss, avg_grad_norm

    @torch.no_grad()
    def validate(self, loader):

        self.model.eval()

        total_loss = 0.0

        for batch in loader:

            x_5m = batch["x_5m"].to(self.device)
            x_15m = batch["x_15m"].to(self.device)
            x_1h = batch["x_1h"].to(self.device)
            y = batch["y"].to(self.device)

            preds = self.model(
                x_5m,
                x_15m,
                x_1h,
            )

            preds = preds.view(-1)
            y = y.view(-1)

            loss = self.criterion(preds, y)

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if self.scheduler is not None:
            self.scheduler.step(avg_loss)

        return avg_loss

    def save_checkpoint(
        self,
        path,
        epoch,
        val_loss,
    ):

        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": (
                    self.optimizer.state_dict()
                ),
                "val_loss": val_loss,
            },
            path,
        )