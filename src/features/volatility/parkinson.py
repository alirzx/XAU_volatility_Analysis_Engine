import numpy as np
import pandas as pd


class ParkinsonVolatility:
    @staticmethod
    def compute(df: pd.DataFrame, window: int) -> pd.Series:
        high_low_log = np.log(df["high"] / df["low"])

        estimator = (
            high_low_log.pow(2)
            .rolling(window=window)
            .mean()
        )

        return np.sqrt(estimator / (4 * np.log(2)))