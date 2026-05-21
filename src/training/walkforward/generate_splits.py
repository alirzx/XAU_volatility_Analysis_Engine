#unused in v1 workflow
from dataclasses import dataclass

import pandas as pd


@dataclass
class WalkForwardSplit:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


class WalkForwardGenerator:
    def __init__(
        self,
        train_months=12,
        val_months=2,
        test_months=2,
    ):
        self.train_months = train_months
        self.val_months = val_months
        self.test_months = test_months

    def generate(self, timestamps: pd.Series):
        timestamps = pd.to_datetime(timestamps)
        start = timestamps.min()
        end = timestamps.max()

        splits = []

        current = start

        while True:
            train_end = current + pd.DateOffset(months=self.train_months)
            val_end = train_end + pd.DateOffset(months=self.val_months)
            test_end = val_end + pd.DateOffset(months=self.test_months)

            if test_end > end:
                break

            splits.append(
                WalkForwardSplit(
                    train_start=current,
                    train_end=train_end,
                    val_start=train_end,
                    val_end=val_end,
                    test_start=val_end,
                    test_end=test_end,
                )
            )

            current += pd.DateOffset(months=self.test_months)

        return splits