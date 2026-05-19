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
        periods: int,
    ) -> pd.Series:
        return (
            df["close"]
            .apply(lambda x: float(x))
            .pipe(lambda s: (s / s.shift(periods)).apply(lambda x: 0 if x <= 0 else x))
        )