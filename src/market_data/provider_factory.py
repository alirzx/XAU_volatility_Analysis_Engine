import os
from pathlib import Path
from typing import Dict

from src.market_data.base import MarketDataProvider
from src.market_data.csv_replay_provider import CSVReplayProvider
from src.market_data.mt5_provider import MT5Provider
from src.utils.env import load_dotenv


load_dotenv()


def build_market_data_provider(provider_name: str | None = None) -> MarketDataProvider:
    provider = (provider_name or os.getenv("XAU_MARKET_DATA_PROVIDER", "csv_replay")).lower()

    if provider == "csv_replay":
        return CSVReplayProvider(csv_paths=_csv_paths_from_env())

    if provider == "mt5":
        return MT5Provider()

    raise ValueError(f"Unsupported market data provider: {provider}")


def _csv_paths_from_env() -> Dict[str, Path]:
    paths = {}
    for timeframe in ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]:
        env_name = f"XAU_CSV_REPLAY_{timeframe.upper().replace('M', 'M').replace('H', 'H')}_PATH"
        value = os.getenv(env_name)
        if value:
            paths[timeframe] = Path(value)

    compact = os.getenv("XAU_CSV_REPLAY_PATHS")
    if compact:
        for part in compact.split(";"):
            if not part.strip() or "=" not in part:
                continue
            timeframe, path = part.split("=", 1)
            paths[timeframe.strip()] = Path(path.strip())

    if not paths:
        raise ValueError(
            "CSV replay provider requires XAU_CSV_REPLAY_PATHS, for example "
            "XAU_CSV_REPLAY_PATHS=5m=data/raw/xau_5m.csv;15m=data/raw/xau_15m.csv"
        )

    return paths
