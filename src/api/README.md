# XAU Volatility Forecasting API

FastAPI service for deployment-ready XAUUSD volatility forecasting model bundles.

The API loads a model bundle, validates input tensor shapes, applies the train-fitted scaler, runs inference, transforms raw log-relative volatility output into market-readable values, and records request/audit logs.

---

## Run

From repository root:

```powershell
venv\Scripts\python.exe -m src.api
```

Explicit Uvicorn:

```powershell
venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```

Bash helper:

```bash
scripts/run_api.sh
```

Open:

```text
http://127.0.0.1:8000/docs
```

If running outside the repository root:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\python.exe -m src.api
```

---

## Configuration

Default settings:

```text
default_model   = bidirectional_multibranch_lstm
artifact_root   = artifacts/model_bundles
evaluation_root = artifacts/evaluation
sequence_root   = data/sequences
```

The API loads `.env` automatically through `src/utils/env.py`. Start from:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` for local or deployment-specific values.

Environment variables:

```text
XAU_API_HOST                   # default: 127.0.0.1
XAU_API_PORT                   # default: 8000
XAU_DEFAULT_MODEL              # default: bidirectional_multibranch_lstm
XAU_MODEL_REGISTRY_PATH        # default: artifacts/model_registry/registry.json
XAU_ARTIFACT_ROOT              # default: artifacts/model_bundles
XAU_EVALUATION_ROOT            # default: artifacts/evaluation
XAU_SEQUENCE_ROOT              # default: data/sequences
XAU_FRESHNESS_CONFIG_PATH      # default: configs/runtime/freshness.yaml
XAU_API_REQUEST_LOG_PATH       # default: logs/api_requests.jsonl
XAU_PREDICTION_AUDIT_LOG_PATH  # default: logs/prediction_audit.jsonl
XAU_PREDICTION_DB_PATH         # default: data/runtime/predictions.db
XAU_API_KEY                    # enables X-API-Key auth when set
XAU_RATE_LIMIT_PER_MINUTE      # default: 120
XAU_RATE_LIMIT_WINDOW_SECONDS  # default: 60
XAU_VOLATILITY_REGIME_NEUTRAL_PCT # default: 0.0
```

When `XAU_API_KEY` is set, protected endpoints require:

```text
X-API-Key: <your-key>
```

For local development you can disable auth by leaving both API key values empty:

```text
XAU_API_KEY=
XAU_WEBAPP_API_KEY=
```

For protected local or production-like runs, set both values to the same secret:

```text
XAU_API_KEY=replace-with-a-long-random-secret
XAU_WEBAPP_API_KEY=replace-with-a-long-random-secret
```

The API reads `XAU_API_KEY`. The Streamlit app reads `XAU_WEBAPP_API_KEY`
and sends it as the `X-API-Key` header. Swagger also exposes an
`Authorize` button; paste the same key there before calling protected
endpoints from `/docs`.

---

## Endpoints

Endpoint guide:

```text
GET /help/endpoints
```

Health and registry:

```text
GET  /health
GET  /health/deep
GET  /registry
GET  /registry/champion
GET  /models
GET  /models/{model_name}
```

Model operations:

```text
POST /models/{model_name}/warmup
POST /models/{model_name}/reload
POST /admin/models/{model_name}/warmup
POST /admin/models/{model_name}/reload
POST /admin/registry/promote
POST /admin/registry/rollback
```

Prediction:

```text
POST /predict
POST /predict/batch
POST /predict/sequence-index
POST /predict/from-candles
GET  /predict/from-candles/example
```

Market buffer and live forecast:

```text
GET  /market/provider/status
GET  /market/buffer/status
POST /market/buffer/refresh
GET  /market/buffer/latest
POST /forecast/live
GET  /forecast/stream
```

Monitoring and delayed labels:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

`GET /help/endpoints` returns grouped endpoint descriptions, auth rules,
inputs, outputs, and operational notes. The Streamlit app renders the same
document in its API Guide tab, so API behavior and dashboard help stay aligned.

---

## Model Bundle Contract

The formal production registry lives at:

```text
artifacts/model_registry/registry.json
```

The registry defines champion, candidate, archived models, target contract, horizon, feature count, and bundle path. The API uses this registry to choose the default champion model.

Expected bundle:

```text
artifacts/model_bundles/<model_name>/
  metadata.json
  model.pt
  model_config.yaml
  scaler.joblib
  feature_columns.json
  target_spec.json
```

The API uses the bundle to load:

- model class and architecture config
- checkpoint weights
- scaler
- feature column order
- sequence window contract
- target specification
- metrics
- model hash/version metadata

---

## Input Contracts

Single-stream models:

```json
{
  "model_name": "transformer",
  "x_5m": [[0.0, 0.0]]
}
```

Actual shape:

```text
x_5m: 64 x 19
```

Multi-branch models:

```json
{
  "model_name": "bidirectional_multibranch_lstm",
  "x_5m": [[0.0, 0.0]],
  "x_15m": [[0.0, 0.0]],
  "x_1h": [[0.0, 0.0]]
}
```

Actual shapes:

```text
x_5m : 64 x 19
x_15m: 32 x 19
x_1h : 16 x 19
```

Stored sequence prediction:

```json
{
  "model_name": "bidirectional_multibranch_lstm",
  "index": 102196
}
```

The index references rows in `data/sequences/*.npy`.

---

## Live Candle Prediction

`POST /predict/from-candles` accepts raw OHLCV candles and rebuilds the deployed feature contract.

Generate a valid smoke-test payload:

```powershell
Invoke-RestMethod `
  -Method Get `
  -Uri "http://127.0.0.1:8000/predict/from-candles/example?model_name=transformer"
```

For a single-stream model:

```json
{
  "model_name": "transformer",
  "candles_5m": [
    {
      "timestamp": "2026-01-01T00:00:00Z",
      "open": 2000.0,
      "high": 2001.0,
      "low": 1999.0,
      "close": 2000.5,
      "volume": 100.0
    }
  ],
  "candles_15m": null,
  "candles_1h": null
}
```

For a multi-branch model:

```json
{
  "model_name": "bidirectional_multibranch_lstm",
  "candles_5m": [],
  "candles_15m": [],
  "candles_1h": []
}
```

Minimum history for the default model:

```text
5m  : 48 rolling bars + 64 sequence rows = 112 raw candles
15m : 48 rolling bars + 32 sequence rows = 80 raw candles
1h  : 48 rolling bars + 16 sequence rows = 64 raw candles
```

Swagger placeholder timestamps such as `"string"` are invalid. Use ISO timestamps such as:

```text
2026-01-01T00:00:00Z
```

---

## Rolling Market Buffer

Production live inference should use the provider-backed flow instead of asking
clients to manually build candle windows.

Freshness and retention policy:

```text
configs/runtime/freshness.yaml
```

Default policy:

```text
5m  : stale after 10 minutes, retain 240 candles
15m : stale after 30 minutes, retain 160 candles
1h  : stale after 120 minutes, retain 120 candles
```

Refresh the buffer:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/market/buffer/refresh `
  -ContentType "application/json" `
  -Body '{"symbol":"XAUUSD","model_name":"champion","source":"csv_replay"}'
```

Check status:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/market/buffer/status?symbol=XAUUSD&model_name=champion"
```

Check provider readiness:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/market/provider/status?symbol=XAUUSD&timeframe=5m&source=csv_replay"
```

The buffer rejects live inference when:

- required timeframe is missing
- there are not enough candles
- latest candle is stale
- latest candle is incomplete
- timestamps are not monotonic
- duplicate timestamps exist
- OHLCV values are invalid

---

## Live Forecast

`POST /forecast/live` is the production-oriented endpoint. The client provides
symbol/model/source only; the API fetches provider candles, updates the rolling
buffer, validates freshness/quality, builds live features, applies the model
bundle scaler, predicts, transforms the output, and writes the audit event.

Request:

```json
{
  "symbol": "XAUUSD",
  "model_name": "champion",
  "source": "mt5",
  "refresh_buffer": true
}
```

Response includes:

- request ID
- resolved model name/status/version/hash
- target and horizon contract
- raw prediction
- volatility ratio and percent change
- regime
- per-timeframe candle counts and freshness state
- `actual_target_available=false` for real live forecasts

Server-sent event stream:

```text
GET /forecast/stream?symbol=XAUUSD&model_name=champion&source=mt5&interval_seconds=60&iterations=0
```

Events are emitted as `text/event-stream`. Each successful forecast event is
persisted to the prediction database, the same as `POST /forecast/live`.

Every successful live forecast is also persisted to SQLite:

```text
data/runtime/predictions.db
```

The persisted row includes request ID, model version/hash, symbol, source,
horizon, raw prediction, transformed values, regime, delayed label fields, and
an input snapshot path under:

```text
data/runtime/input_snapshots/
```

---

## Delayed Labels And Monitoring

The target is only observable after the forecast horizon matures. For the
current 4-hour horizon, live predictions are initially unlabeled. Later:

```text
POST /admin/labels/run
```

fetches historical candles, rebuilds the realized-volatility target, updates
the SQLite row, and calculates error, absolute error, and squared error.

Monitoring endpoints:

```text
GET /monitoring/live
GET /monitoring/drift
GET /monitoring/performance
GET /monitoring/label-status
```

They expose live prediction distributions, regime frequency, label coverage,
rolling labeled performance, and basic drift warnings.

---

## Output Contract

Prediction response:

```json
{
  "request_id": "3c62a568-4a30-4f21-8b40-c58b3b47a610",
  "model_name": "bidirectional_multibranch_lstm",
  "model_type": "multi",
  "model_version": "2026-05-...",
  "model_hash": "sha256...",
  "prediction": 0.5795,
  "prediction_transformed": {
    "raw_log_relative": 0.5795,
    "volatility_ratio": 1.7854,
    "volatility_change_pct": 78.54,
    "volatility_regime": "expansion",
    "regime_neutral_threshold_pct": 0.0
  },
  "volatility_regime": "expansion",
  "timestamp": "2026-01-01T12:00:00+00:00",
  "target": {
    "column": "y",
    "type": "log_relative_future_realized_volatility",
    "horizon_bars": 48,
    "master_timeframe": "5m",
    "horizon_minutes": 240
  },
  "input_shapes": {
    "x_5m": [64, 19],
    "x_15m": [32, 19],
    "x_1h": [16, 19]
  },
  "metrics": {},
  "actual_target": null,
  "actual_target_transformed": null,
  "sequence_index": null
}
```

The raw prediction is the model output in log-relative volatility space.

Market-readable transforms:

```text
volatility_ratio      = exp(prediction)
volatility_change_pct = (exp(prediction) - 1) * 100
```

Regime classification:

```text
expansion   : volatility_change_pct > XAU_VOLATILITY_REGIME_NEUTRAL_PCT
contraction : volatility_change_pct < -XAU_VOLATILITY_REGIME_NEUTRAL_PCT
neutral     : inside the threshold band
```

---

## Observability

Response headers:

```text
X-Request-ID
X-Process-Time-Ms
```

Runtime log files:

```text
logs/api_requests.jsonl
logs/prediction_audit.jsonl
```

Deep health includes:

- default model readiness
- available model list
- artifact/sequence path status
- route latency summary

---

## Docker

```powershell
docker compose up --build api webapp
```

API:

```text
http://127.0.0.1:8000
```

The Docker service mounts local runtime artifacts:

```text
./artifacts:/app/artifacts:ro
./data/sequences:/app/data/sequences:ro
./data/splits:/app/data/splits:ro
./reports:/app/reports
./logs:/app/logs
```

---

## Smoke Checks

Health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Stored sequence:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/predict/sequence-index `
  -ContentType "application/json" `
  -Body '{"model_name":"bidirectional_multibranch_lstm","index":102196}'
```

Model warmup:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/models/bidirectional_multibranch_lstm/warmup
```
