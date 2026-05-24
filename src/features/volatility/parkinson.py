import numpy as np
import pandas as pd


class ParkinsonVolatility:

    @staticmethod
    def compute(
        df: pd.DataFrame,
        window: int,
    ) -> pd.Series:
        """
        Parkinson volatility estimator.

        Uses high-low range.

        More efficient than close-close volatility
        under continuous diffusion assumptions.
        """

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        high_low_log = np.log(
            high / low
        )

        estimator = (
            high_low_log.pow(2)
            .rolling(window=window)
            .mean()
        )

        parkinson = np.sqrt(
            estimator / (4 * np.log(2))
        )

        return parkinson