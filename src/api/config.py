from pathlib import Path
from dataclasses import dataclass


@dataclass(frozen=True)
class APISettings:
    app_name: str = "XAU Volatility Forecasting API"
    version: str = "1.0.0"
    default_model: str = "bidirectional_multibranch_lstm"
    artifact_root: Path = Path("artifacts/model_bundles")
    evaluation_root: Path = Path("artifacts/evaluation")
    sequence_root: Path = Path("data/sequences")


settings = APISettings()
