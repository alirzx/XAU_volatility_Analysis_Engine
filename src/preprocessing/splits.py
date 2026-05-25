from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger()


@dataclass
class SplitResult:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class ChronologicalSplitter:

    @staticmethod
    def split(df: pd.DataFrame, train_ratio=0.7, validation_ratio=0.15):

        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Index must be DatetimeIndex")

        n = len(df)

        train_end = int(n * train_ratio)
        val_end = train_end + int(n * validation_ratio)

        logger.info(f"Split sizes | train={train_end} val={val_end-train_end} test={n-val_end}")

        return SplitResult(
            train=df.iloc[:train_end].copy(),
            validation=df.iloc[train_end:val_end].copy(),
            test=df.iloc[val_end:].copy(),
        )