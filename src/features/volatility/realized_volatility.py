import numpy as np
import pandas as pd


class RealizedVolatilityFeatures:

    EPSILON = 1e-8

    @staticmethod
    def log_returns(df: pd.DataFrame):
        close = df["close"].astype(float).replace(0, np.nan)
        return np.log(close / close.shift(1))

    @staticmethod
    def rolling_realized_volatility(returns: pd.Series, window: int):
        return np.sqrt(
            returns.pow(2).rolling(window=window, min_periods=window).sum()
        )

    @staticmethod
    def rolling_std(returns: pd.Series, window: int):
        return returns.rolling(window=window, min_periods=window).std()