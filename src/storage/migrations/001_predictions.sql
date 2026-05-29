CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_hash TEXT,
    model_version TEXT,
    source TEXT,
    horizon_minutes INTEGER,
    raw_prediction REAL,
    volatility_ratio REAL,
    volatility_change_pct REAL,
    regime TEXT,
    actual_target REAL,
    error REAL,
    absolute_error REAL,
    squared_error REAL,
    label_available INTEGER DEFAULT 0,
    request_id TEXT,
    latency_ms REAL,
    input_snapshot_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
ON predictions(created_at);

CREATE INDEX IF NOT EXISTS idx_predictions_model_name
ON predictions(model_name);

CREATE INDEX IF NOT EXISTS idx_predictions_label_available
ON predictions(label_available);
