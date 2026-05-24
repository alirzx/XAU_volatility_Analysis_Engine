import numpy as np
import pandas as pd


class ReturnFeatures:

    @staticmethod
    def pct_return(
        df: pd.DataFrame,
        periods: int,
    ) -> pd.Series:

        return df["close"].pct_change(periods=periods)

    @staticmethod
    def log_return(
        df: pd.DataFrame,
        periods: int = 1,
    ) -> pd.Series:
        """
        Stable logarithmic returns.

        log(close_t / close_t-periods)

        Prevents invalid values from:
        - division by zero
        - negative prices
        """

        close = df["close"].astype(float)

        close = close.replace(0, np.nan)

        log_ret = np.log(
            close / close.shift(periods)
        )

        return log_ret

    @staticmethod
    def normalized_return(
        returns: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Volatility-normalized returns.

        Useful for regime robustness.
        """

        rolling_std = (
            returns
            .rolling(window=window)
            .std()
        )

        normalized = returns / (
            rolling_std + 1e-8
        )

        return normalized