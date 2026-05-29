# XAUUSD Volatility Forecasting Engine

Production-oriented research, training, evaluation, and inference system for forecasting **future realized volatility of XAUUSD** from leakage-safe multi-timeframe OHLCV features.

The project now covers the full ML product path:

```text
raw candles -> clean features -> causal sequences -> train/evaluate models
            -> export model bundles -> serve FastAPI -> operate Streamlit dashboard
```

Current default API model:

```text
bidirectional_multibranch_lstm
```

It consumes synchronized 5m, 15m, and 1h windows and predicts log-relative realized volatility over the next 4 hours.

---

## Project Goals

- Build a reproducible volatility forecasting workflow for XAUUSD.
- Preserve time-series causality and avoid target leakage.
- Compare several deep sequence models on the same data contract.
- Export deployment-ready model bundles with checkpoint, scaler, config, feature columns, and target definition.
- Serve predictions through a production-style REST API.
- Provide an API-driven Streamlit dashboard for inference, monitoring, model operations, and report inspection.

This project forecasts **volatility expansion/contraction**, not price direction.

---

## System Architecture

```text
configs/
  data_config.yaml
  volatility_features.yaml
        |
        v
src/pipelines/build_feature_pipeline.py
        |
        v
data/features/<timeframe>/features_<timeframe>.parquet
        |
        v
src/sequence/builders/multi_time_frame_builder.py
        |
        v
data/sequences/x_5m.npy, x_15m.npy, x_1h.npy, y.npy, timestamps.npy
        |
        v
src/data/splitters/time_series_split.py
        |
        v
train / validation / test indices
        |
        v
src/training/*
        |
        v
artifacts/models/ + artifacts/model_bundles/<model>/
        |
        v
src/evaluation/*
        |
        v
artifacts/evaluation/ + reports/pipeline_visualizations/
        |
        v
src/api/
        |
        v
src/webapp/
```

---

## Visual Reports

The pipeline generates visual diagnostics under `reports/pipeline_visualizations/`.

Raw market data:

![Raw close distribution](reports/pipeline_visualizations/raw/5m/raw_close_distribution.png)

Feature diagnostics:

![Feature correlation matrix](reports/pipeline_visualizations/features/5m/feature_correlation_matrix.png)

Sequence target diagnostics:

![Sequence target distribution](reports/pipeline_visualizations/sequences/sequence_target_distribution.png)

Model comparison:

![Validation RMSE by model](reports/pipeline_visualizations/evaluation/rmse_by_model.png)

Training dynamics:

![Validation loss by model](reports/pipeline_visualizations/training/validation_loss_by_model.png)

---

## Target Definition

The model predicts **log-relative future realized volatility**:

```text
y_t = log(future_RV_t,H + eps) - log(current_RV_t + eps)
```

where:

```text
future_RV_t,H = sqrt(sum of future squared log returns over H bars)
current_RV_t  = sqrt(sum of recent squared log returns over 20 bars)
```

Current production horizon:

```text
master timeframe : 5m
horizon bars     : 48
horizon minutes  : 240
horizon meaning  : next 4 hours
```

The raw model output is kept in log-relative space for training and evaluation. API and dashboard responses also expose market-readable transforms:

```text
volatility_ratio      = exp(raw_output)
volatility_change_pct = (exp(raw_output) - 1) * 100
```

Regime labels are derived from the transformed percent change:

```text
expansion   : volatility_change_pct > threshold
contraction : volatility_change_pct < -threshold
neutral     : otherwise
```

The threshold is controlled by `XAU_VOLATILITY_REGIME_NEUTRAL_PCT`. The default is `0.0`, so any positive change is expansion and any negative change is contraction. Set `2.0` to classify changes between `-2%` and `+2%` as neutral.

Example:

```text
raw_output = 0.50
ratio      = 1.65x
pct change = +64.9%
```

Interpretation: future realized volatility is forecast to be about 65% higher than current realized volatility.

---

## Feature Contract

The active model feature contract has 19 columns:

```text
open, high, low, close, volume,
log_return,
rv_12, std_12, parkinson_12,
rv_24, std_24, parkinson_24,
rv_48, std_48, parkinson_48,
ret_1, ret_3, ret_6, ret_12
```

Feature families:

- OHLCV price/volume state.
- Log return.
- Rolling realized volatility.
- Rolling standard deviation.
- Parkinson high-low volatility.
- Return momentum over 1, 3, 6, and 12 bars.

Feature config:

```text
configs/volatility/volatility_features.yaml
```

---

## Sequence And Window Contract

Sequence artifacts:

```text
data/sequences/x_5m.npy
data/sequences/x_15m.npy
data/sequences/x_1h.npy
data/sequences/y.npy
data/sequences/timestamps.npy
data/sequences/feature_columns.json
data/sequences/metadata.json
```

Single-stream models:

```text
x_5m: 64 x 19
```

Multi-branch models:

```text
x_5m : 64 x 19
x_15m: 32 x 19
x_1h : 16 x 19
```

The sequence builder uses a causal anchor:

```text
input windows contain only rows strictly before the forecast timestamp
```

The active builder writes arrays with a disk-backed `memmap` flow to reduce RAM pressure during large sequence creation.

Current split contract:

```text
train      : early chronological region
validation : middle chronological region
test       : final chronological region
```

Stored sequence index mode in the API and dashboard reads directly from these arrays. A sequence index is a row number in `data/sequences`, not a live-market request.

---

## Models

Implemented architectures:

| Model | Input | Purpose |
|---|---|---|
| LSTM | single 5m stream | recurrent baseline |
| GRU | single 5m stream | lighter recurrent baseline |
| TCN | single 5m stream | temporal convolution baseline |
| Transformer | single 5m stream | attention-based baseline |
| MultiBranch LSTM | 5m + 15m + 1h | multi-timeframe recurrent model |
| Bidirectional MultiBranch LSTM | 5m + 15m + 1h | current default API model |

Default full pipeline currently trains/evaluates:

```text
transformer
multibranch_lstm
bidirectional_multibranch_lstm
tcn
```

LSTM and GRU are implemented and configurable, but are not active in the current default `main.py` model list.

---

## Current Benchmarks

Comparison artifacts:

```text
artifacts/evaluation/model_comparison_validation.csv
artifacts/evaluation/model_comparison_test.csv
artifacts/evaluation/final_model_report.json
```

Validation ranking from the current artifacts:

| Rank | Model | MAE | RMSE | R2 | Direction Accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | bidirectional_multibranch_lstm | ~0.239 | ~0.316 | ~0.610 | ~0.877 |
| 2 | multibranch_lstm | ~0.241 | ~0.319 | ~0.602 | ~0.877 |
| 3 | tcn | ~0.295 | ~0.384 | ~0.423 | ~0.866 |
| 4 | transformer | ~0.304 | ~0.397 | ~0.384 | ~0.859 |

Test ranking from the current artifacts:

| Rank | Model | MAE | RMSE | R2 | Direction Accuracy |
|---:|---|---:|---:|---:|---:|
| 1 | multibranch_lstm | ~0.337 | ~0.432 | ~0.295 | ~0.856 |
| 2 | bidirectional_multibranch_lstm | ~0.345 | ~0.440 | ~0.271 | ~0.855 |
| 3 | transformer | ~0.471 | ~0.595 | ~-0.336 | ~0.834 |
| 4 | tcn | ~0.536 | ~0.711 | ~-0.907 | ~0.792 |

The default model is selected by validation ranking. The test result shows that final production model selection should be explicitly governed by a validation-selection/test-confirmation policy.

---

## Model Bundle Contract

Deployment-ready bundles live under:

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

The API loads all inference-critical contracts from the bundle:

- model architecture and weights
- scaler fitted on training data
- feature column order
- target definition
- sequence window sizes
- model metadata
- validation metrics
- model hash/version metadata

---

## Repository Layout

```text
configs/
  data/                         # raw data/timeframe configuration
  volatility/                   # feature and target settings

data/
  raw/                          # local raw CSV data, gitignored
  features/                     # generated parquet features, gitignored
  sequences/                    # generated numpy tensors, gitignored
  splits/                       # chronological split indices, gitignored

artifacts/
  models/                       # training checkpoints, gitignored
  model_bundles/                # deployment bundles, gitignored
  model_registry/               # champion/candidate/archive registry
  evaluation/                   # metrics/predictions/plots, gitignored
  training/                     # training histories/plots, gitignored

reports/
  pipeline_visualizations/      # tracked/generated visual report assets

src/
  api/                          # FastAPI service
  data/                         # loaders, validation, splits, scalers
  evaluation/                   # metrics, reporting, comparison, plots
  features/                     # feature and target engineering
  inference/                    # script/real-time inference wrappers
  market_data/                  # provider abstraction for CSV replay and brokers
  model_registry/               # formal production model registry
  models/                       # model classes and YAML configs
  pipelines/                    # feature and visualization pipelines
  preprocessing/                # leakage-safe scaling utilities
  sequence/                     # sequence builders and datasets
  training/                     # training entrypoints and artifact export
  utils/                        # logging/config helpers
  webapp/                       # Streamlit dashboard

test/
  api/                          # API contract and bundle smoke tests
  data/                         # leakage, sequence, feature parity tests
  integration/
  model/
  unit/

scripts/
  run_api.sh
  run_webapp.sh
  run_product_stack.sh
  run_full_pipeline.sh
```

---

## Install

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create local environment config:

```powershell
Copy-Item .env.example .env
```

On bash:

```bash
cp .env.example .env
```

From outside the repo root, set:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
```

---

## Environment Configuration

Runtime behavior is controlled by `.env`.

Tracked template:

```text
.env.example
```

Local runtime file:

```text
.env
```

`.env` is intentionally gitignored because it can contain API keys and deployment-specific paths.

Main variables:

| Variable | Purpose | Default |
|---|---|---|
| `XAU_API_HOST` | API bind host | `127.0.0.1` |
| `XAU_API_PORT` | API port | `8000` |
| `XAU_API_KEY` | optional API key auth | empty |
| `XAU_RATE_LIMIT_PER_MINUTE` | API rate limit | `120` |
| `XAU_RATE_LIMIT_WINDOW_SECONDS` | rate-limit window | `60` |
| `XAU_VOLATILITY_REGIME_NEUTRAL_PCT` | neutral band for regime labels | `0.0` |
| `XAU_WEBAPP_HOST` | Streamlit bind host | `0.0.0.0` |
| `XAU_WEBAPP_PORT` | Streamlit port | `8501` |
| `XAU_WEBAPP_API_BASE_URL` | API URL used by dashboard | `http://127.0.0.1:8000` |
| `XAU_WEBAPP_API_KEY` | dashboard API key header value | empty |
| `XAU_DEFAULT_MODEL` | default served model | `bidirectional_multibranch_lstm` |
| `XAU_MODEL_REGISTRY_PATH` | formal model registry path | `artifacts/model_registry/registry.json` |
| `XAU_ARTIFACT_ROOT` | model bundle root | `artifacts/model_bundles` |
| `XAU_EVALUATION_ROOT` | evaluation metrics root | `artifacts/evaluation` |
| `XAU_SEQUENCE_ROOT` | sequence tensor root | `data/sequences` |
| `XAU_REPORT_ROOT` | report artifact root | `reports/pipeline_visualizations` |
| `XAU_LOG_DIR` | log directory | `logs` |
| `XAU_GLOBAL_LOG_PATH` | global pipeline log | `logs/global_pipeline.log` |
| `XAU_API_REQUEST_LOG_PATH` | API request JSONL log | `logs/api_requests.jsonl` |
| `XAU_PREDICTION_AUDIT_LOG_PATH` | prediction audit JSONL log | `logs/prediction_audit.jsonl` |
| `XAU_MARKET_DATA_PROVIDER` | market data provider name | `csv_replay` |
| `XAU_CSV_REPLAY_PATHS` | replay CSV map | empty |

The Python runtime loads `.env` through `src/utils/env.py`. The API settings, logger paths, Streamlit defaults, Docker Compose stack, and shell run scripts all use these values.

Example:

```text
XAU_API_HOST=127.0.0.1
XAU_API_PORT=8000
XAU_API_KEY=
XAU_WEBAPP_PORT=8501
XAU_WEBAPP_API_BASE_URL=http://127.0.0.1:8000
XAU_DEFAULT_MODEL=bidirectional_multibranch_lstm
XAU_VOLATILITY_REGIME_NEUTRAL_PCT=0.0
XAU_ARTIFACT_ROOT=artifacts/model_bundles
XAU_SEQUENCE_ROOT=data/sequences
XAU_LOG_DIR=logs
```

---

## Run The Full Pipeline

Windows:

```powershell
venv\Scripts\python.exe main.py
```

Bash helper:

```bash
scripts/run_full_pipeline.sh
```

Stages:

```text
1. feature pipeline
2. sequence pipeline
3. chronological split pipeline
4. visualization pipeline
5. model training
6. validation evaluation
7. test evaluation
8. model comparison artifact generation
9. final visualization refresh
```

---

## Run The API

Windows:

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

Optional API protection:

```powershell
# edit .env first:
# XAU_API_KEY=change-me
# XAU_RATE_LIMIT_PER_MINUTE=120
# XAU_RATE_LIMIT_WINDOW_SECONDS=60

venv\Scripts\python.exe -m src.api
```

Then send:

```text
X-API-Key: change-me
```

---

## API Endpoints

Health and operations:

```text
GET  /health
GET  /health/deep
GET  /help/endpoints
GET  /registry
GET  /registry/champion
GET  /models
GET  /models/{model_name}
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

Market buffer and production live forecast:

```text
GET  /market/provider/status
GET  /market/buffer/status
POST /market/buffer/refresh
GET  /market/buffer/latest
POST /forecast/live
GET  /forecast/stream
```

Prediction history and monitoring:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

Runtime observability:

```text
request_id in responses
X-Request-ID response header
X-Process-Time-Ms response header
logs/api_requests.jsonl
logs/prediction_audit.jsonl
```

---

## API Examples

Stored sequence prediction:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/predict/sequence-index `
  -ContentType "application/json" `
  -Body '{"model_name":"bidirectional_multibranch_lstm","index":102196}'
```

Generate a valid live-candle example:

```powershell
Invoke-RestMethod `
  -Method Get `
  -Uri "http://127.0.0.1:8000/predict/from-candles/example?model_name=transformer"
```

Live-candle endpoint requirements:

```text
single-stream model:
  candles_5m

multi-branch model:
  candles_5m
  candles_15m
  candles_1h
```

Minimum raw candles for the default multi-branch model:

```text
5m  : 48 rolling bars + 64 sequence rows = 112 minimum, 240 retained
15m : 48 rolling bars + 32 sequence rows = 80 minimum, 160 retained
1h  : 48 rolling bars + 16 sequence rows = 64 minimum, 120 retained
```

Each candle:

```json
{
  "timestamp": "2026-01-01T00:00:00Z",
  "open": 2000.0,
  "high": 2001.0,
  "low": 1999.0,
  "close": 2000.5,
  "volume": 100.0
}
```

Provider-backed live forecast:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/forecast/live `
  -ContentType "application/json" `
  -Body '{"symbol":"XAUUSD","model_name":"champion","source":"csv_replay","refresh_buffer":true}'
```

Real-time stream clients can use:

```text
GET /forecast/stream?symbol=XAUUSD&model_name=champion&source=mt5&interval_seconds=60&iterations=0
```

The stream returns server-sent events. Each successful event is persisted to
SQLite just like `/forecast/live`.

Freshness and retention rules are configured in:

```text
configs/runtime/freshness.yaml
```

No live forecast runs unless all required timeframes pass candle count,
freshness, monotonic timestamp, completeness, and OHLCV quality checks.

Successful live forecasts are persisted to:

```text
data/runtime/predictions.db
```

The database enables delayed labels, queryable forecast history, live
performance metrics, prediction drift checks, and request-ID debugging. Input
snapshots are written under:

```text
data/runtime/input_snapshots/
```

---

## API Response Contract

Prediction responses include raw and transformed values:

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
  }
}
```

---

## Run The Web App

Start the API first, then:

```powershell
venv\Scripts\streamlit.exe run src\webapp\app.py
```

Bash helper:

```bash
scripts/run_webapp.sh
```

Open:

```text
http://localhost:8501
```

Dashboard tabs:

- `Inference`: stored sequence and feature-window JSON predictions.
- `Live Candles`: provider readiness, provider-backed `/forecast/live`, SSE stream URL, buffer refresh/status, and manual `/predict/from-candles`.
- `Models & Ops`: registry state, deep health, latency summary, model warmup/reload, model metrics.
- `Monitoring`: SQLite prediction history, drift warnings, delayed-label job, live performance.
- `Contract`: target, feature columns, sequence windows, version, hash.
- `API Guide`: endpoint help rendered from `/help/endpoints`.
- `Reports`: browse local plots and CSV report artifacts.

The web app is a REST client. It does not import or execute PyTorch models directly.

---

## Production Model Registry

The active production model is governed by:

```text
artifacts/model_registry/registry.json
```

The registry defines:

```text
champion  -> currently served default model
candidate -> next model under review
archived  -> available but not promoted models
```

The API no longer relies on `.env` alone to decide the active production model. `.env` configures where the registry lives, while `registry.json` defines the champion.

Registry modules:

```text
src/model_registry/registry.py
src/model_registry/promotion.py
src/model_registry/schemas.py
```

Useful endpoints:

```text
GET  /registry
GET  /registry/champion
POST /admin/registry/promote
POST /admin/registry/rollback
```

---

## Market Data Providers

The project now includes a provider abstraction for real-market integration:

```text
src/market_data/base.py
src/market_data/schemas.py
src/market_data/csv_replay_provider.py
src/market_data/mt5_provider.py
src/market_data/provider_factory.py
```

Provider interface:

```text
fetch_historical_candles(symbol, timeframe, limit)
fetch_candles_between(symbol, timeframe, start, end)
latest_candle(symbol, timeframe)
```

Every provider returns normalized candles:

```json
{
  "timestamp": "2026-05-29T12:00:00Z",
  "open": 2341.25,
  "high": 2342.10,
  "low": 2338.90,
  "close": 2340.50,
  "volume": 1234.0,
  "symbol": "XAUUSD",
  "timeframe": "5m",
  "source": "csv_replay"
}
```

CSV replay configuration:

```text
XAU_MARKET_DATA_PROVIDER=csv_replay
XAU_CSV_REPLAY_PATHS=5m=data/raw/xau_5m.csv;15m=data/raw/xau_15m.csv;1h=data/raw/xau_1h.csv
```

MT5 support is provided as a runtime connector stub. It activates only when the `MetaTrader5` package and terminal integration are available.

---

## Docker Runtime

Build and run API plus Streamlit:

```powershell
Copy-Item .env.example .env
docker compose up --build api webapp
```

Or:

```bash
scripts/run_product_stack.sh
```

Services:

```text
api    -> http://127.0.0.1:8000
webapp -> http://127.0.0.1:8501
```

Mounted runtime directories:

```text
artifacts/
data/sequences/
data/splits/
reports/
logs/
```

---

## Testing And Verification

Run all tests:

```powershell
venv\Scripts\python.exe -m pytest -q
```

Avoid local `.pytest_cache` permission issues:

```powershell
venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Compile smoke checks:

```powershell
venv\Scripts\python.exe -m py_compile src\api\app.py src\webapp\app.py
```

Current coverage includes:

- API contract smoke tests.
- Model bundle loading.
- Streamlit compile smoke test.
- Offline/live feature parity.
- Sequence causality.
- Chronological split integrity.
- Scaler leakage behavior.
- Model forward checks.

---

## Production Status

Already implemented:

- leakage-safe feature/target/sequence workflow
- memory-efficient sequence builder
- train/validation/test evaluation
- model comparison CSVs and final report JSON
- model bundle contract
- formal champion/candidate/archive model registry
- FastAPI service
- live-candle prediction endpoint
- CSV replay and MT5 market-data provider abstraction
- request IDs and latency headers
- optional API-key auth
- in-memory rate limiting
- model warmup/reload endpoints
- prediction audit logs
- Streamlit operations dashboard
- Docker Compose runtime

Recommended next production steps:

- add CI for tests, Docker build, API smoke, and Streamlit smoke
- pin dependency lockfile
- add OANDA and broker WebSocket market-data providers
- add websocket/streaming prediction mode
- add registry approval workflow and promotion audit trail
- add drift monitoring and alerting
- add persistent prediction storage
- add auth beyond static API key for public deployment
- add uncertainty intervals or ensemble predictions
