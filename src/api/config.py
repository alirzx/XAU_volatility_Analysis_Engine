from pathlib import Path
from dataclasses import dataclass

from src.utils.env import env_int, env_optional, env_path, env_str, load_dotenv


load_dotenv()

@dataclass(frozen=True)
class APISettings:
    app_name: str = env_str("XAU_API_APP_NAME", "XAU Volatility Forecasting API")
    version: str = env_str("XAU_API_VERSION", "1.0.0")
    host: str = env_str("XAU_API_HOST", "127.0.0.1")
    port: int = env_int("XAU_API_PORT", 8000)
    default_model: str = env_str("XAU_DEFAULT_MODEL", "bidirectional_multibranch_lstm")
    artifact_root: Path = env_path("XAU_ARTIFACT_ROOT", "artifacts/model_bundles")
    model_registry_path: Path = env_path(
        "XAU_MODEL_REGISTRY_PATH",
        "artifacts/model_registry/registry.json",
    )
    evaluation_root: Path = env_path("XAU_EVALUATION_ROOT", "artifacts/evaluation")
    sequence_root: Path = env_path("XAU_SEQUENCE_ROOT", "data/sequences")
    freshness_config_path: Path = env_path(
        "XAU_FRESHNESS_CONFIG_PATH",
        "configs/runtime/freshness.yaml",
    )
    api_request_log_path: Path = env_path(
        "XAU_API_REQUEST_LOG_PATH",
        "logs/api_requests.jsonl",
    )
    audit_log_path: Path = env_path(
        "XAU_PREDICTION_AUDIT_LOG_PATH",
        "logs/prediction_audit.jsonl",
    )
    prediction_db_path: Path = env_path(
        "XAU_PREDICTION_DB_PATH",
        "data/runtime/predictions.db",
    )
    api_key: str | None = env_optional("XAU_API_KEY")
    rate_limit_per_minute: int = env_int("XAU_RATE_LIMIT_PER_MINUTE", 120)
    rate_limit_window_seconds: int = env_int("XAU_RATE_LIMIT_WINDOW_SECONDS", 60)
    volatility_regime_neutral_pct: float = float(
        env_str("XAU_VOLATILITY_REGIME_NEUTRAL_PCT", "0.0")
    )


settings = APISettings()
