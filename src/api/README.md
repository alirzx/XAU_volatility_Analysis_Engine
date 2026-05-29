# XAU Volatility Forecasting API

FastAPI service for deployment-ready XAUUSD volatility forecasting. The API loads formal model bundles, validates the model contract, serves stored-sequence/manual/live predictions, manages the production registry, persists live forecasts, rebuilds delayed labels, and exposes monitoring reports.

---

## Role In The Platform

```text
model registry + model bundle
-> ForecastModelService
-> prediction endpoints
-> SQLite prediction store
-> delayed labels
-> monitoring endpoints
-> Streamlit dashboard
```

The API is the only runtime component that loads PyTorch checkpoints and scalers. The Streamlit app is only a REST client.

The service is deliberately contract-heavy. It loads the model checkpoint, model YAML, scaler, feature column list, target spec, and sequence metadata from the selected model bundle. A request that cannot satisfy that bundle contract should fail early instead of producing a silent bad forecast.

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

If running outside repository root:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\python.exe -m src.api
```

---

## Configuration

The API loads `.env` through `src/utils/env.py`.

Create local config:

```powershell
Copy-Item .env.example .env
```

Important variables:

```text
XAU_API_HOST
XAU_API_PORT
XAU_API_KEY
XAU_RATE_LIMIT_PER_MINUTE
XAU_RATE_LIMIT_WINDOW_SECONDS
XAU_DEFAULT_MODEL
XAU_MODEL_REGISTRY_PATH
XAU_ARTIFACT_ROOT
XAU_EVALUATION_ROOT
XAU_SEQUENCE_ROOT
XAU_FRESHNESS_CONFIG_PATH
XAU_MARKET_DATA_PROVIDER
XAU_CSV_REPLAY_PATHS
XAU_PREDICTION_DB_PATH
XAU_API_REQUEST_LOG_PATH
XAU_PREDICTION_AUDIT_LOG_PATH
XAU_VOLATILITY_REGIME_NEUTRAL_PCT
```

Authentication:

```text
XAU_API_KEY=<secret>
```

Protected requests must send:

```text
X-API-Key: <secret>
```

For local no-auth mode:

```text
XAU_API_KEY=
XAU_WEBAPP_API_KEY=
```

Swagger `/docs` exposes an `Authorize` button for `X-API-Key`.

---

## API Layers

```text
src/api/app.py                  # FastAPI app, routers, middleware
src/api/config.py               # env-driven runtime settings
src/api/schemas.py              # request/response schemas
src/api/middleware/             # request IDs, auth, rate limit
src/api/routers/                # endpoint groups
src/api/services/model_loader.py # bundle loading and inference
src/api/services/live_features.py
src/api/services/live_forecast.py
src/api/services/audit_logger.py
```

Middleware:

- `X-Request-ID` request/response trace ID
- `X-Process-Time-Ms` latency header
- structured request JSONL log
- optional static API key auth
- in-memory rate limiting

---

## Model Bundle Contract

The API loads deployable bundles from:

```text
artifacts/model_bundles/<model_name>/
```

Required files:

```text
metadata.json
model.pt
model_config.yaml
scaler.joblib
feature_columns.json
target_spec.json
```

Loaded contract:

- model class and architecture config
- checkpoint weights
- train-fitted scaler
- feature column order
- model input windows
- target type and horizon
- metrics
- model version/hash

The API validates tensor shapes before inference.

---

## Production Registry

Registry file:

```text
artifacts/model_registry/registry.json
```

Registry states:

```text
champion  : default production model
candidate : model under review
archived  : available but inactive
```

`model_name="champion"` resolves to the registry champion. The API should not rely on `.env` alone for the production model.

Registry endpoints:

```text
GET  /registry
GET  /registry/champion
POST /admin/registry/promote
POST /admin/registry/rollback
```

---

## Endpoint Summary

Health/help:

```text
GET /health
GET /health/deep
GET /help/endpoints
```

Models:

```text
GET  /models
GET  /models/{model_name}
POST /models/{model_name}/warmup
POST /models/{model_name}/reload
```

Prediction:

```text
POST /predict
POST /predict/batch
POST /predict/sequence-index
GET  /predict/from-candles/example
POST /predict/from-candles
POST /forecast/live
GET  /forecast/stream
```

Market data:

```text
GET  /market/provider/status
GET  /market/buffer/status
POST /market/buffer/refresh
GET  /market/buffer/latest
```

Monitoring and delayed labels:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

---

## Prediction Inputs

Feature-window prediction:

```json
{
  "model_name": "bidirectional_multibranch_lstm",
  "x_5m": [[0.0]],
  "x_15m": [[0.0]],
  "x_1h": [[0.0]],
  "timestamp": "2026-01-01T00:00:00Z"
}
```

Expected multi-branch shapes:

```text
x_5m : 64 x 19
x_15m: 32 x 19
x_1h : 16 x 19
```

Stored sequence prediction:

```json
{
  "model_name": "champion",
  "index": 102196
}
```

`index` is a row in `data/sequences/*.npy`. This mode is for diagnostics and historical validation, not live trading.

Manual candle prediction:

```json
{
  "model_name": "champion",
  "candles_5m": [],
  "candles_15m": [],
  "candles_1h": []
}
```

Use the example endpoint for a valid payload:

```text
GET /predict/from-candles/example?model_name=champion
```

Swagger placeholder timestamps like `"string"` are invalid. Use ISO timestamps:

```text
2026-01-01T00:00:00Z
```

---

## Live Forecast Workflow

Production endpoint:

```text
POST /forecast/live
```

Request:

```json
{
  "symbol": "XAUUSD",
  "model_name": "champion",
  "source": "mt5",
  "refresh_buffer": true
}
```

Workflow:

```text
resolve model
-> fetch provider candles
-> update rolling buffer
-> validate freshness and OHLCV quality
-> build live features in bundle feature order
-> apply train-fitted scaler
-> run model
-> transform prediction
-> write JSONL audit
-> persist SQLite row
-> return forecast
```

Live forecast response includes:

- request ID
- symbol and source
- resolved model name/status/version/hash
- target contract
- raw prediction
- volatility ratio
- volatility percent change
- regime
- input shapes
- per-timeframe data status
- SQLite prediction ID

---

## Server-Sent Forecast Stream

Endpoint:

```text
GET /forecast/stream
```

Example:

```text
GET /forecast/stream?symbol=XAUUSD&model_name=champion&source=mt5&interval_seconds=60&iterations=0
```

Parameters:

```text
symbol
model_name
source
refresh_buffer
interval_seconds
iterations
```

`iterations=0` keeps the stream open.

Events:

```text
event: forecast
data: {...}

event: error
data: {"status":"error","detail":"..."}
```

Every successful stream forecast is persisted to SQLite like `POST /forecast/live`.

---

## Market Data And Buffer

Provider status:

```text
GET /market/provider/status?symbol=XAUUSD&timeframe=5m&source=csv_replay
```

MT5 provider requirements:

```text
XAU_MARKET_DATA_PROVIDER=mt5
XAU_MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
XAU_MT5_LOGIN=12345678
XAU_MT5_PASSWORD=your-password
XAU_MT5_SERVER=Broker-Demo
XAU_MT5_USE_CLOSED_CANDLES=true
```

The API uses the installed `MetaTrader5` Python package to communicate with a
running local MetaTrader 5 terminal. The terminal must be connected to a broker
server and should be logged in to a demo or live account. Symbol names are
broker-specific; test with `/market/provider/status` before live forecasting.

`XAU_MT5_USE_CLOSED_CANDLES=true` makes the provider skip the still-forming
current candle and request the latest completed bars.

The API does not create an MT5 account and does not connect directly to a broker
without the terminal. The normal production setup is: install MT5, log in to a
broker demo or live account, keep the terminal running, then run the API process
on the same machine. If credentials are supplied through `.env`, the provider
will attempt `mt5.login(...)`; otherwise it uses the existing terminal session.

Buffer refresh:

```text
POST /market/buffer/refresh
```

Request:

```json
{
  "symbol": "XAUUSD",
  "model_name": "champion",
  "source": "csv_replay"
}
```

Freshness policy:

```text
configs/runtime/freshness.yaml
```

Default retention:

```text
5m  : 240 candles
15m : 160 candles
1h  : 120 candles
```

Reject conditions:

- missing timeframe
- not enough candles
- stale latest candle
- incomplete latest candle
- non-monotonic timestamps
- duplicate timestamps
- invalid OHLCV

---

## Output Contract

Prediction response:

```json
{
  "request_id": "uuid",
  "model_name": "bidirectional_multibranch_lstm",
  "model_type": "multi",
  "model_version": "2026-05-...",
  "model_hash": "sha256...",
  "prediction": 0.5795,
  "prediction_transformed": {
    "raw_log_relative": 0.5795,
    "volatility_ratio": 1.7854,
    "volatility_change_pct": 78.54,
    "volatility_regime": "expansion"
  },
  "target": {
    "type": "log_relative_future_realized_volatility",
    "horizon_bars": 48,
    "horizon_minutes": 240
  },
  "input_shapes": {
    "x_5m": [64, 19],
    "x_15m": [32, 19],
    "x_1h": [16, 19]
  }
}
```

Transform formulas:

```text
volatility_ratio      = exp(prediction)
volatility_change_pct = (exp(prediction) - 1) * 100
```

---

## Persistent Prediction Database

SQLite path:

```text
data/runtime/predictions.db
```

SQLite is available through Python's standard `sqlite3` module, so no pip
installation is required. The database is intentionally local and simple for the
first production stage. It gives the API a queryable forecast history without
requiring Postgres infrastructure yet.

Migration:

```text
src/storage/migrations/001_predictions.sql
```

Each live forecast writes:

- ID
- created timestamp
- symbol
- model name/hash/version
- source
- horizon
- raw prediction
- transformed values
- regime
- request ID
- input snapshot path

This row is first written when the prediction is made. At that point
`label_available=0` because the future 4-hour target is not known yet. The
delayed labeling job later updates the same row with `actual_target`, `error`,
`absolute_error`, and `squared_error`.

Snapshots:

```text
data/runtime/input_snapshots/
```

---

## Delayed Labels

Live targets are delayed because the 4-hour future window must complete.

Run label job:

```text
POST /admin/labels/run
```

Request:

```json
{
  "limit": 100,
  "source": "csv_replay"
}
```

Workflow:

```text
find matured unlabeled predictions
-> fetch baseline and future 5m candles
-> rebuild target
-> update prediction row
-> calculate error metrics
```

---

## Monitoring

Endpoints:

```text
GET /monitoring/live
GET /monitoring/drift
GET /monitoring/performance
GET /monitoring/label-status
```

Monitoring reports include:

- prediction count
- label coverage
- raw prediction distribution
- volatility percent-change distribution
- regime frequency
- delayed-label MAE/RMSE/bias
- direction accuracy
- drift warnings

Feature drift reference stats are currently marked as not configured until exported from training. Prediction and residual monitoring are active.

---

## Observability

Headers:

```text
X-Request-ID
X-Process-Time-Ms
```

Logs:

```text
logs/api_requests.jsonl
logs/prediction_audit.jsonl
logs/global_pipeline.log
```

Deep health:

```text
GET /health/deep
```

Returns model readiness, artifact path status, sequence path status, available models, and latency summary.

---

## Smoke Checks

Health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Provider:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/market/provider/status?symbol=XAUUSD&timeframe=5m&source=csv_replay"
```

Live forecast:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/forecast/live `
  -ContentType "application/json" `
  -Body '{"symbol":"XAUUSD","model_name":"champion","source":"csv_replay","refresh_buffer":true}'
```

Tests:

```powershell
venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```
