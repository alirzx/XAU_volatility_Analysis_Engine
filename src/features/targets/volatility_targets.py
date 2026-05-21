import numpy as np
import pandas as pd
    

class VolatilityTargets:

    @staticmethod
    def future_realized_volatility(
        returns: pd.Series,
        horizon: int,
    ) -> pd.Series:

        future_rv = (
            returns.pow(2)
            .rolling(window=horizon)
            .sum()
            .shift(-horizon)
        )

        return np.sqrt(future_rv)