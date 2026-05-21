from pathlib import Path

import pandas as pd

from src.data.loader.csv_loader import XAUCsvLoader
from src.data.preprocessing.cleaning import MarketDataCleaner
from src.data.preprocessing.gap_analysis import GapAnalyzer
from src.data.validation.schema_validator import SchemaValidator
from src.data.validation.time_validator import TimeSeriesValidator
from src.features.momentum.returns import ReturnFeatures
from src.features.targets.volatility_targets import VolatilityTargets
from src.features.volatility.parkinson import ParkinsonVolatility
from src.features.volatility.realized_volatility import (
    RealizedVolatilityFeatures,
)
from src.utils.config import load_yaml
from src.utils.logger import get_logger


logger = get_logger()


TIMEFRAME_TO_FREQ = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

class FeaturePipeline:
    def __init__(self):
        self.data_config = load_yaml(
            "configs/data/data_config.yaml"
        )

        self.feature_config = load_yaml(
            "configs/volatility/volatility_features.yaml"
        )

        self.raw_dir = Path(
            self.data_config["paths"]["raw_data_dir"]
        )

        self.feature_dir = Path(
            self.data_config["paths"]["feature_dir"]
        )

        self.loader = XAUCsvLoader(self.raw_dir)

    def process_timeframe(self, timeframe: str):
        logger.info(f"Processing timeframe: {timeframe}")

        file_name = self.data_config["csv_mapping"][timeframe]

        df = self.loader.load_csv(file_name)

        df = MarketDataCleaner.standardize_columns(df)
        df = MarketDataCleaner.parse_datetime(df)
        df = MarketDataCleaner.remove_duplicates(df)
        df = MarketDataCleaner.enforce_numeric(df)

        SchemaValidator.validate_columns(df.reset_index())

        TimeSeriesValidator.validate_datetime_index(df)
        TimeSeriesValidator.validate_monotonic(df)
        TimeSeriesValidator.validate_duplicates(df)

        gap_report = GapAnalyzer.analyze(
            df=df,
            frequency=TIMEFRAME_TO_FREQ[timeframe],
        )

        logger.info(
            f"Gap analysis | tf={timeframe} | completeness={gap_report.completeness_ratio:.4f}"
        )

        returns = RealizedVolatilityFeatures.log_returns(df)

        df["log_return"] = returns

        for window in self.feature_config["volatility"]["rolling_std_windows"]:
            df[f"rolling_std_{window}"] = (
                RealizedVolatilityFeatures.rolling_std(
                    returns=returns,
                    window=window,
                )
            )

            df[f"realized_volatility_{window}"] = (
                RealizedVolatilityFeatures.rolling_realized_volatility(
                    returns=returns,
                    window=window,
                )
            )

            df[f"parkinson_volatility_{window}"] = (
                ParkinsonVolatility.compute(
                    df=df,
                    window=window,
                )
            )

        for periods in self.feature_config["momentum"]["return_windows"]:
            df[f"return_{periods}"] = (
                ReturnFeatures.pct_return(
                    df=df,
                    periods=periods,
                )
            )

        for horizon in self.feature_config["targets"]["future_horizons"]:
            df[f"target_future_rv_{horizon}"] = (
                VolatilityTargets.future_realized_volatility(
                    returns=returns,
                    horizon=horizon,
                )
            )

        df = df.dropna()

        save_dir = self.feature_dir / timeframe
        save_dir.mkdir(parents=True, exist_ok=True)

        save_path = save_dir / f"features_{timeframe}.parquet"

        df.to_parquet(save_path)

        logger.info(f"Saved feature dataset to: {save_path}")

    def run(self):
        for timeframe in ["5m", "15m", "1h", "4h"]:
            self.process_timeframe(timeframe)


if __name__ == "__main__":
    pipeline = FeaturePipeline()
    pipeline.run()