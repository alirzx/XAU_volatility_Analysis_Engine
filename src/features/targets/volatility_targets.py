import numpy as np
import pandas as pd


class VolatilityTargets:
    @staticmethod
    def future_realized_volatility(
        returns: pd.Series,
        horizon: int,
    ) -> pd.Series:
        target = np.sqrt(
            returns.shift(-horizon)
            .pow(2)
            .rolling(window=horizon)
            .sum()
        )

        return target