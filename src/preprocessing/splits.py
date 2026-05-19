from dataclasses import dataclass

import pandas as pd


@dataclass
class SplitResult:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class ChronologicalSplitter:
    @staticmethod
    def split(
        df: pd.DataFrame,
        train_ratio: float = 0.7,
        validation_ratio: float = 0.15,
    ) -> SplitResult:
        n = len(df)

        train_end = int(n * train_ratio)
        validation_end = train_end + int(n * validation_ratio)

        train = df.iloc[:train_end]
        validation = df.iloc[train_end:validation_end]
        test = df.iloc[validation_end:]

        return SplitResult(
            train=train,
            validation=validation,
            test=test,
        )