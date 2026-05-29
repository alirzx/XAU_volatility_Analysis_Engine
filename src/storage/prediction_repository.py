from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from src.api.config import settings
from src.storage.database import connect, initialize_database
from src.storage.schemas import PredictionRecord


class PredictionRepository:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path or settings.prediction_db_path)
        initialize_database(self.db_path)

    def create_prediction(self, record: PredictionRecord) -> PredictionRecord:
        with connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions (
                    id, created_at, symbol, model_name, model_hash, model_version,
                    source, horizon_minutes, raw_prediction, volatility_ratio,
                    volatility_change_pct, regime, actual_target, error,
                    absolute_error, squared_error, label_available, request_id,
                    latency_ms, input_snapshot_path
                )
                VALUES (
                    :id, :created_at, :symbol, :model_name, :model_hash,
                    :model_version, :source, :horizon_minutes, :raw_prediction,
                    :volatility_ratio, :volatility_change_pct, :regime,
                    :actual_target, :error, :absolute_error, :squared_error,
                    :label_available, :request_id, :latency_ms, :input_snapshot_path
                )
                """,
                record.__dict__,
            )
            conn.commit()
        return record

    def create_from_forecast(
        self,
        forecast: Dict[str, Any],
        input_snapshot_path: Optional[str] = None,
    ) -> PredictionRecord:
        prediction = forecast.get("prediction") or {}
        target = forecast.get("target") or {}
        created_at = forecast.get("timestamp") or _utc_now_iso()
        record = PredictionRecord(
            id=str(uuid4()),
            created_at=created_at,
            symbol=forecast["symbol"],
            model_name=forecast["model_name"],
            model_hash=forecast.get("model_hash"),
            model_version=forecast.get("model_version"),
            source=forecast.get("source"),
            horizon_minutes=target.get("horizon_minutes"),
            raw_prediction=prediction.get("raw"),
            volatility_ratio=prediction.get("volatility_ratio"),
            volatility_change_pct=prediction.get("volatility_change_pct"),
            regime=prediction.get("regime"),
            request_id=forecast.get("request_id"),
            input_snapshot_path=input_snapshot_path,
        )
        return self.create_prediction(record)

    def unlabeled_due(self, limit: int = 100) -> List[PredictionRecord]:
        now = datetime.now(timezone.utc)
        with connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM predictions
                WHERE label_available = 0
                  AND horizon_minutes IS NOT NULL
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        due = []
        for row in rows:
            record = _record_from_row(row)
            created_at = _parse_datetime(record.created_at)
            if created_at + timedelta(minutes=record.horizon_minutes or 0) <= now:
                due.append(record)
        return due

    def update_label(self, prediction_id: str, actual_target: float) -> None:
        with connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT raw_prediction FROM predictions WHERE id = ?",
                (prediction_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Prediction not found: {prediction_id}")

            raw_prediction = row["raw_prediction"]
            error = (
                float(raw_prediction) - float(actual_target)
                if raw_prediction is not None
                else None
            )
            conn.execute(
                """
                UPDATE predictions
                SET actual_target = ?,
                    error = ?,
                    absolute_error = ?,
                    squared_error = ?,
                    label_available = 1
                WHERE id = ?
                """,
                (
                    float(actual_target),
                    error,
                    abs(error) if error is not None else None,
                    error * error if error is not None else None,
                    prediction_id,
                ),
            )
            conn.commit()

    def recent(self, limit: int = 500, labeled_only: bool = False) -> List[PredictionRecord]:
        where = "WHERE label_available = 1" if labeled_only else ""
        with connect(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT * FROM predictions {where} ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def label_status(self) -> Dict[str, Any]:
        with connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(label_available) AS labeled
                FROM predictions
                """
            ).fetchone()
        total = int(row["total"] or 0)
        labeled = int(row["labeled"] or 0)
        return {
            "total": total,
            "labeled": labeled,
            "unlabeled": total - labeled,
            "label_coverage": labeled / total if total else 0.0,
        }


def get_prediction_repository() -> PredictionRepository:
    return PredictionRepository()


def _record_from_row(row) -> PredictionRecord:
    return PredictionRecord(**{key: row[key] for key in row.keys()})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
