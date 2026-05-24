from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.utils.logger import get_logger


logger = get_logger()


@dataclass
class SplitData:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


class TimeSeriesSplitter:

    def __init__(
        self,
        train_ratio=0.7,
        val_ratio=0.15,
    ):

        if train_ratio + val_ratio >= 1.0:
            raise ValueError(
                "train_ratio + val_ratio must be < 1.0"
            )

        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

    def split(self, n: int):

        if n <= 0:
            raise ValueError(
                "Dataset length must be > 0"
            )

        train_end = int(
            n * self.train_ratio
        )

        val_end = int(
            n * (
                self.train_ratio
                + self.val_ratio
            )
        )

        train_idx = np.arange(0, train_end)

        val_idx = np.arange(
            train_end,
            val_end,
        )

        test_idx = np.arange(
            val_end,
            n,
        )

        # safety validation
        assert len(
            set(train_idx).intersection(val_idx)
        ) == 0

        assert len(
            set(val_idx).intersection(test_idx)
        ) == 0

        logger.info(
            f"Chronological split | "
            f"train={len(train_idx)} | "
            f"val={len(val_idx)} | "
            f"test={len(test_idx)}"
        )

        return SplitData(
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx,
        )


def run_split():

    base = Path("data/sequences")

    y_path = base / "y.npy"

    if not y_path.exists():
        raise FileNotFoundError(
            f"Missing target file: {y_path}"
        )

    y = np.load(y_path)

    n = len(y)

    logger.info(
        f"Loaded target array with {n} samples"
    )

    splitter = TimeSeriesSplitter()

    splits = splitter.split(n)

    out = Path("data/splits")

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        out / "train_idx.npy",
        splits.train_idx,
    )

    np.save(
        out / "val_idx.npy",
        splits.val_idx,
    )

    np.save(
        out / "test_idx.npy",
        splits.test_idx,
    )

    logger.info(
        "Time-series split artifacts saved"
    )


if __name__ == "__main__":
    run_split()