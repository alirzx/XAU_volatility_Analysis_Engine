import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.api.middleware.request_id import get_request_id
from src.api.schemas import Candle
from src.api.services.audit_logger import prediction_audit_logger
from src.api.services.live_features import latest_feature_window
from src.api.services.model_loader import get_model_service
from src.model_registry.registry import get_production_registry
from src.storage.prediction_repository import get_prediction_repository
from src.streaming.stream_state import get_live_stream_state


def run_live_forecast(
    symbol: str,
    model_name: Optional[str] = "champion",
    source: Optional[str] = None,
    refresh_buffer: bool = True,
) -> dict:
    resolved_model = _resolve_model_name(model_name)
    service = get_model_service(resolved_model)
    state = get_live_stream_state()

    refresh_status = None
    if refresh_buffer:
        refresh_status = state.refresh(
            symbol=symbol,
            model_name=service.model_name,
            source=source,
        )

    windows, validations = state.latest_windows(symbol, service.model_name)
    cfg = service.sequence_config
    feature_columns = service.feature_columns

    x_5m, timestamp = latest_feature_window(
        candles=_to_api_candles(windows["5m"]),
        feature_columns=feature_columns,
        window=int(cfg.get("window_5m", 64)),
        name="candles_5m",
    )

    if service.model_type == "multi":
        x_15m, _ = latest_feature_window(
            candles=_to_api_candles(windows["15m"]),
            feature_columns=feature_columns,
            window=int(cfg.get("window_15m", 32)),
            name="candles_15m",
        )
        x_1h, _ = latest_feature_window(
            candles=_to_api_candles(windows["1h"]),
            feature_columns=feature_columns,
            window=int(cfg.get("window_1h", 16)),
            name="candles_1h",
        )
    else:
        x_15m = None
        x_1h = None

    response = service.predict(
        x_5m=x_5m,
        x_15m=x_15m,
        x_1h=x_1h,
        timestamp=timestamp,
    )
    response["request_id"] = get_request_id()

    transformed = response["prediction_transformed"]
    payload = {
        "request_id": response.get("request_id"),
        "symbol": symbol,
        "source": source,
        "model_name": response["model_name"],
        "model_status": _model_status(response["model_name"]),
        "model_type": response["model_type"],
        "model_version": response.get("model_version"),
        "model_hash": response.get("model_hash"),
        "target": response["target"],
        "timestamp": response.get("timestamp"),
        "prediction": {
            "raw": response["prediction"],
            "volatility_ratio": transformed.get("volatility_ratio"),
            "volatility_change_pct": transformed.get("volatility_change_pct"),
            "regime": transformed.get("volatility_regime"),
            "interpretation": transformed.get("interpretation"),
        },
        "input_shapes": response["input_shapes"],
        "data_status": {
            "fresh": all(v.status == "ready" for v in validations.values()),
            "timeframes": {
                timeframe: {
                    "candles": validation.count,
                    "required": validation.required,
                    "latest": validation.latest_timestamp,
                    "fresh": validation.fresh,
                    "status": validation.status,
                    "reason": validation.reason,
                    "details": validation.details,
                }
                for timeframe, validation in validations.items()
            },
        },
        "actual_target": None,
        "actual_target_available": False,
    }

    prediction_audit_logger.log_prediction(
        {
            **response,
            "symbol": symbol,
            "source": source,
            "data_status": payload["data_status"],
            "refresh_status": refresh_status,
        },
        source="live_forecast",
    )
    snapshot_path = _write_input_snapshot(payload, windows)
    record = get_prediction_repository().create_from_forecast(
        payload,
        input_snapshot_path=str(snapshot_path),
    )
    payload["prediction_id"] = record.id
    return payload


def _to_api_candles(candles):
    return [Candle(**candle.to_api_candle()) for candle in candles]


def _resolve_model_name(model_name: Optional[str]) -> Optional[str]:
    if model_name in (None, "", "champion"):
        return get_production_registry().champion_name()
    return model_name


def _model_status(model_name: str) -> str:
    document = get_production_registry().load()
    model = document.models.get(model_name)
    return model.status if model else "unregistered"


def _write_input_snapshot(payload: dict, windows) -> Path:
    created = datetime.now(timezone.utc)
    request_id = payload.get("request_id") or "no_request_id"
    path = (
        Path("data/runtime/input_snapshots")
        / created.strftime("%Y%m%d")
        / f"{request_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "created_at": created.isoformat(),
        "symbol": payload.get("symbol"),
        "model_name": payload.get("model_name"),
        "source": payload.get("source"),
        "data_status": payload.get("data_status"),
        "windows": {
            timeframe: [candle.model_dump(mode="json") for candle in candles]
            for timeframe, candles in windows.items()
        },
    }
    path.write_text(json.dumps(snapshot, indent=2, default=str), encoding="utf-8")
    return path
