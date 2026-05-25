from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from loguru import logger as default_logger


@dataclass
class EarlyStoppingResult:
    improved: bool
    should_stop: bool
    best_score: float
    counter: int


class EarlyStopping:

    def __init__(
        self,
        patience: int = 10,
        mode: str = "min",
        min_delta: float = 0.0,
        verbose: bool = True,
        logger=None,
    ):

        if mode not in ["min", "max"]:
            raise ValueError("mode must be 'min' or 'max'")

        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.verbose = verbose

        self.logger = logger if logger is not None else default_logger

        self.best_score = float("inf") if mode == "min" else -float("inf")
        self.counter = 0

    def _is_improvement(self, score: float) -> bool:

        if self.mode == "min":
            return score < (self.best_score - self.min_delta)

        return score > (self.best_score + self.min_delta)

    def step(
        self,
        current_score: float,
        trainer=None,
        checkpoint_path: Optional[str] = None,
        epoch: Optional[int] = None,
    ) -> EarlyStoppingResult:

        improved = self._is_improvement(current_score)

        if improved:

            self.best_score = current_score
            self.counter = 0

            if trainer and checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

                trainer.save_checkpoint(
                    path=str(checkpoint_path),
                    epoch=epoch,
                    val_loss=current_score,
                )

            if self.verbose:
                self.logger.info(
                    f"New best model saved | val={current_score:.6f}"
                )

        else:

            self.counter += 1

            if self.verbose:
                self.logger.warning(
                    f"No improvement | patience={self.counter}/{self.patience}"
                )

        should_stop = self.counter >= self.patience

        if should_stop and self.verbose:
            self.logger.warning("Early stopping triggered")

        return EarlyStoppingResult(
            improved=improved,
            should_stop=should_stop,
            best_score=self.best_score,
            counter=self.counter,
        )