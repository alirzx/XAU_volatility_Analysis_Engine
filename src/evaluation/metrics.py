import numpy as np

from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


class RegressionMetrics:

    @staticmethod
    def mae(y_true, y_pred):
        return float(mean_absolute_error(y_true, y_pred))

    @staticmethod
    def mse(y_true, y_pred):
        return float(mean_squared_error(y_true, y_pred))

    @staticmethod
    def rmse(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))

    @staticmethod
    def r2(y_true, y_pred):
        return float(r2_score(y_true, y_pred))

    @staticmethod
    def bias(y_true, y_pred):
        return float(np.mean(y_pred - y_true))

    @staticmethod
    def residual_std(y_true, y_pred):
        residuals = y_pred - y_true
        return float(np.std(residuals))

    @staticmethod
    def correlation(y_true, y_pred):

        if len(y_true) < 2:
            return 0.0

        corr, _ = pearsonr(y_true, y_pred)

        if np.isnan(corr):
            return 0.0

        return float(corr)

    @staticmethod
    def spearman_correlation(y_true, y_pred):

        if len(y_true) < 2:
            return 0.0

        corr, _ = spearmanr(y_true, y_pred)

        if np.isnan(corr):
            return 0.0

        return float(corr)

    @staticmethod
    def volatility_direction_accuracy(y_true, y_pred):
        """
        Correct metric for:

        target = log(future_rv) - log(current_rv)

        Positive:
            future volatility expansion

        Negative:
            future volatility contraction
        """

        if len(y_true) == 0:
            return 0.0

        correct = (
            np.sign(y_true)
            == np.sign(y_pred)
        )

        return float(np.mean(correct))

    @staticmethod
    def distribution_stats(values):

        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median": float(np.median(values)),
        }

    @classmethod
    def compute_all(cls, y_true, y_pred):

        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)

        residuals = y_pred - y_true

        metrics = {
            "mae": cls.mae(y_true, y_pred),
            "mse": cls.mse(y_true, y_pred),
            "rmse": cls.rmse(y_true, y_pred),
            "r2": cls.r2(y_true, y_pred),

            # CORE VOLATILITY FORECASTING METRICS
            "correlation": cls.correlation(y_true, y_pred),
            "spearman_correlation": cls.spearman_correlation(
                y_true,
                y_pred,
            ),

            "volatility_direction_accuracy":
                cls.volatility_direction_accuracy(
                    y_true,
                    y_pred,
                ),

            "bias": cls.bias(y_true, y_pred),

            "residual_std": cls.residual_std(
                y_true,
                y_pred,
            ),

            "prediction_distribution":
                cls.distribution_stats(y_pred),

            "target_distribution":
                cls.distribution_stats(y_true),

            "residual_distribution":
                cls.distribution_stats(residuals),
        }

        return metrics