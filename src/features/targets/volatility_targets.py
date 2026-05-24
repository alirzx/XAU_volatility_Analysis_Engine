import numpy as np
import pandas as pd


class VolatilityTargets:

    @staticmethod
    def future_realized_volatility(returns: pd.Series, horizon: int):
        squared = returns.pow(2).values
        out = []

        for i in range(len(squared)):
            end = i + 1 + horizon
            if end > len(squared):
                out.append(np.nan)
                continue

            rv = np.sqrt(np.sum(squared[i + 1:end]))
            out.append(rv)

        return pd.Series(out, index=returns.index)

    @staticmethod
    def relative_future_volatility(
        returns: pd.Series,
        horizon: int,
        eps: float = 1e-8,
    ):
        squared = returns.pow(2).values

        future = []
        for i in range(len(squared)):
            end = i + 1 + horizon
            if end > len(squared):
                future.append(np.nan)
                continue

            future.append(np.sqrt(np.sum(squared[i + 1:end])))

        future = pd.Series(future, index=returns.index)

        current = np.sqrt(returns.pow(2).rolling(20).sum())

        return np.log(future + eps) - np.log(current + eps)