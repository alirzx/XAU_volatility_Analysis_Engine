import numpy as np
import pandas as pd


class RealizedVolatilityFeatures:
    @staticmethod
    def log_returns(df: pd.DataFrame) -> pd.Series:
        return np.log(df["close"] / df["close"].shift(1))

    @staticmethod
    def rolling_realized_volatility(
        returns: pd.Series,
        window: int,
    ) -> pd.Series:
        return np.sqrt(
            returns.pow(2)
            .rolling(window=window)
            .sum()
        )

    @staticmethod
    def rolling_std(
        returns: pd.Series,
        window: int,
    ) -> pd.Series:
        return returns.rolling(window=window).std()