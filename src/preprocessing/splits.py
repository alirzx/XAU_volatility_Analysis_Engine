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
    def validate_time_series(df: pd.DataFrame):

        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Index must be DatetimeIndex")

        if not df.index.is_monotonic_increasing:
            raise ValueError("Time index must be sorted")

    @staticmethod
    def split(
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        validation_ratio: float = 0.15,
    ) -> SplitResult:

        ChronologicalSplitter.validate_time_series(df)

        n = len(df)

        train_end = int(n * train_ratio)
        val_end = train_end + int(n * validation_ratio)

        train = df.iloc[:train_end].copy()
        validation = df.iloc[train_end:val_end].copy()
        test = df.iloc[val_end:].copy()

        logger.info(
            "========== SPLIT REPORT =========="
        )
        logger.info(f"Total samples: {n}")
        logger.info(f"Train: {len(train)} ({train_ratio:.2f})")
        logger.info(f"Val: {len(validation)} ({validation_ratio:.2f})")
        logger.info(f"Test: {len(test)}")
        logger.info(
            f"Train range: {train.index.min()} → {train.index.max()}"
        )
        logger.info(
            f"Val range:   {validation.index.min()} → {validation.index.max()}"
        )
        logger.info(
            f"Test range:  {test.index.min()} → {test.index.max()}"
        )
        logger.info("===================================")

        return SplitResult(
            train=train,
            validation=validation,
            test=test,
        )