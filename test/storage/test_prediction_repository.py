from pathlib import Path

from src.storage.prediction_repository import PredictionRepository


def test_prediction_repository_creates_and_labels_forecast(tmp_path: Path):
    repo = PredictionRepository(tmp_path / "predictions.db")
    record = repo.create_from_forecast(
        {
            "request_id": "req_1",
            "timestamp": "2026-05-29T12:00:00+00:00",
            "symbol": "XAUUSD",
            "source": "csv_replay",
            "model_name": "bidirectional_multibranch_lstm",
            "model_hash": "abc",
            "model_version": "v1",
            "target": {"horizon_minutes": 240},
            "prediction": {
                "raw": 0.2,
                "volatility_ratio": 1.22,
                "volatility_change_pct": 22.0,
                "regime": "expansion",
            },
        },
        input_snapshot_path="snapshot.json",
    )

    repo.update_label(record.id, actual_target=0.1)
    labeled = repo.recent(labeled_only=True)

    assert len(labeled) == 1
    assert labeled[0].request_id == "req_1"
    assert labeled[0].label_available == 1
    assert round(labeled[0].error, 6) == 0.1
    assert round(labeled[0].absolute_error, 6) == 0.1
    assert round(labeled[0].squared_error, 6) == 0.01
