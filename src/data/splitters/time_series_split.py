from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class SplitData:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


class TimeSeriesSplitter:

    def __init__(self, train_ratio=0.7, val_ratio=0.15):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

    def split(self, n: int):

        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        return SplitData(
            train_idx=np.arange(0, train_end),
            val_idx=np.arange(train_end, val_end),
            test_idx=np.arange(val_end, n),
        )


def run_split():

    base = Path("data/sequences")

    y = np.load(base / "y.npy")
    n = len(y)

    splitter = TimeSeriesSplitter()
    splits = splitter.split(n)

    out = Path("data/splits")
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "train_idx.npy", splits.train_idx)
    np.save(out / "val_idx.npy", splits.val_idx)
    np.save(out / "test_idx.npy", splits.test_idx)

    print("Split completed")
    print(len(splits.train_idx), len(splits.val_idx), len(splits.test_idx))


if __name__ == "__main__":
    run_split()