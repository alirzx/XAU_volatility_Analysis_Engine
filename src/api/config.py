from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class APISettings:
    app_name: str = "XAU Volatility Forecasting API"
    version: str = "1.0.0"
    default_model: str = "bidirectional_multibranch_lstm"
    artifact_root: Path = Path("artifacts/model_bundles")
    evaluation_root: Path = Path("artifacts/evaluation")
    sequence_root: Path = Path("data/sequences")
    api_request_log_path: Path = Path("logs/api_requests.jsonl")
    audit_log_path: Path = Path("logs/prediction_audit.jsonl")
    api_key: str | None = os.getenv("XAU_API_KEY")
    rate_limit_per_minute: int = int(os.getenv("XAU_RATE_LIMIT_PER_MINUTE", "120"))
    rate_limit_window_seconds: int = int(os.getenv("XAU_RATE_LIMIT_WINDOW_SECONDS", "60"))


settings = APISettings()
