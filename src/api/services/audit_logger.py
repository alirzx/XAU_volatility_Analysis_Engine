import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

from src.api.config import settings
from src.api.middleware.request_id import get_request_id


class PredictionAuditLogger:
    def __init__(self, path: Path = settings.audit_log_path):
        self.path = Path(path)
        self._lock = Lock()

    def log_prediction(
        self,
        response: Dict[str, Any],
        source: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        event = {
            "event": "prediction",
            "request_id": get_request_id(),
            "source": source,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "model_name": response.get("model_name"),
            "model_version": response.get("model_version"),
            "model_hash": response.get("model_hash"),
            "prediction": response.get("prediction"),
            "prediction_transformed": response.get("prediction_transformed"),
            "volatility_regime": response.get("volatility_regime"),
            "timestamp": response.get("timestamp"),
            "input_shapes": response.get("input_shapes"),
            "sequence_index": response.get("sequence_index"),
        }

        if extra:
            event["extra"] = extra

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, default=str, separators=(",", ":"))

        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


prediction_audit_logger = PredictionAuditLogger()
