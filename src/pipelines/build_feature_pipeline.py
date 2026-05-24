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
from src.features.volatility.realized_volatility import RealizedVolatilityFeatures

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
        self.data_config = load_yaml("configs/data/data_config.yaml")
        self.feature_config = load_yaml("configs/volatility/volatility_features.yaml")

        self.raw_dir = Path(self.data_config["paths"]["raw_data_dir"])
        self.feature_dir = Path(self.data_config["paths"]["feature_dir"])

        self.loader = XAUCsvLoader(self.raw_dir)

    def process_timeframe(self, timeframe: str):

        logger.info("=" * 80)
        logger.info(f"FEATURE PIPELINE START | {timeframe}")
        logger.info("=" * 80)

        file_name = self.data_config["csv_mapping"][timeframe]
        df = self.loader.load_csv(file_name)

        logger.info(f"Raw shape: {df.shape}")

        # ---------------- CLEANING ----------------
        df = MarketDataCleaner.standardize_columns(df)
        df = MarketDataCleaner.parse_datetime(df)
        df = MarketDataCleaner.remove_duplicates(df)
        df = MarketDataCleaner.enforce_numeric(df)

        MarketDataCleaner.validate_market_structure(df)

        logger.info(f"After cleaning: {df.shape}")

        # ---------------- VALIDATION ----------------
        SchemaValidator.validate_columns(df.reset_index())
        TimeSeriesValidator.validate_datetime_index(df)
        TimeSeriesValidator.validate_monotonic(df)
        TimeSeriesValidator.validate_duplicates(df)

        gap = GapAnalyzer.analyze(df, TIMEFRAME_TO_FREQ[timeframe])
        logger.info(f"Gap completeness: {gap.completeness_ratio:.4f}")

        # ---------------- FEATURES ----------------
        returns = RealizedVolatilityFeatures.log_returns(df)
        df["log_return"] = returns

        for w in self.feature_config["volatility"]["rolling_std_windows"]:
            df[f"rv_{w}"] = RealizedVolatilityFeatures.rolling_realized_volatility(returns, w)
            df[f"std_{w}"] = RealizedVolatilityFeatures.rolling_std(returns, w)
            df[f"parkinson_{w}"] = ParkinsonVolatility.compute(df, w)

        for p in self.feature_config["momentum"]["return_windows"]:
            df[f"ret_{p}"] = ReturnFeatures.pct_return(df, p)

        # ---------------- TARGET (SINGLE CANONICAL) ----------------
        horizon = self.feature_config["targets"]["future_horizons"][0]

        df["target"] = VolatilityTargets.log_relative_future_volatility(
            returns=returns,
            horizon=horizon,
        )

        # ---------------- FINAL CLEAN ----------------
        df = df.replace([float("inf"), -float("inf")], pd.NA)
        df = df.dropna()

        logger.info(f"Final dataset shape: {df.shape}")
        logger.info(f"Target stats: mean={df['target'].mean():.6f}, std={df['target'].std():.6f}")

        # ---------------- SAVE ----------------
        save_dir = self.feature_dir / timeframe
        save_dir.mkdir(parents=True, exist_ok=True)

        save_path = save_dir / f"features_{timeframe}.parquet"
        df.to_parquet(save_path)

        logger.info(f"Saved: {save_path}")

    def run(self):
        for tf in ["5m", "15m", "1h", "4h"]:
            self.process_timeframe(tf)


if __name__ == "__main__":
    FeaturePipeline().run()