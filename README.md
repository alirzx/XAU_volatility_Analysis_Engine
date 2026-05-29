# XAUUSD Volatility Forecasting Platform

a Production-oriented Volatility ForeCasting Engine, contain training, evaluation, inference, monitoring, and live-market operations platform for forecasting future realized volatility of XAUUSD.

The project forecasts volatility expansion/contraction, not price direction. The production model predicts log-relative future realized volatility over the next 4 hours from causal multi-timeframe OHLCV feature windows.

Current champion model:

```text
bidirectional_multibranch_lstm
```

Current production target:

```text
target type      : log_relative_future_realized_volatility
master timeframe : 5m
horizon bars     : 48
horizon minutes  : 240
```

---

## Contents

- [System Overview](#system-overview)
- [End-To-End Architecture](#end-to-end-architecture)
- [Repository Layout](#repository-layout)
- [Data And Feature Pipeline](#data-and-feature-pipeline)
- [Target Methodology](#target-methodology)
- [Sequence Contract](#sequence-contract)
- [Modeling Methodology](#modeling-methodology)
- [Evaluation And Benchmarking](#evaluation-and-benchmarking)
- [Model Bundles And Registry](#model-bundles-and-registry)
- [Live Market Data And Streaming](#live-market-data-and-streaming)
- [Inference And API Layer](#inference-and-api-layer)
- [Persistent Prediction Store](#persistent-prediction-store)
- [Delayed Labeling](#delayed-labeling)
- [Monitoring And Drift](#monitoring-and-drift)
- [Streamlit Operations App](#streamlit-operations-app)
- [Configuration](#configuration)
- [Runbooks](#runbooks)
- [Testing](#testing)
- [Production Status And Roadmap](#production-status-and-roadmap)

---

## System Overview

The system covers the full lifecycle:

```text
raw OHLCV candles
-> clean/preprocess
-> feature engineering
-> causal sequence creation
-> chronological train/validation/test split
-> train multiple deep forecasting models
-> evaluate and compare models
-> export deployment bundles
-> promote model through formal registry
-> serve FastAPI inference
-> operate Streamlit dashboard
-> stream live forecasts
-> persist predictions
-> rebuild delayed labels
-> monitor drift and live performance
```

Primary guarantees:

- Feature order is loaded from model bundle artifacts, not guessed.
- Scalers are loaded from training artifacts.
- Input tensors are shape-validated before inference.
- Live forecasts are blocked when market data is stale, invalid, incomplete, or insufficient.
- Production default model is resolved through the formal model registry.
- Live predictions are persisted to SQLite for audit, delayed labels, and monitoring.

The project is designed around explicit contracts. Data pipelines produce a fixed feature and target definition, training exports that definition into model bundles, and the API refuses inputs that do not match the bundle. This is especially important in financial ML because the most dangerous failures are often silent: a wrong scaler, wrong feature order, stale candle, or wrong horizon can produce confident but unusable forecasts.

---

## End-To-End Architecture

```mermaid
flowchart TD
    A[Raw OHLCV Data] --> B[Cleaning and Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Target Builder]
    C --> E[Multi-Timeframe Sequence Builder]
    D --> E
    E --> F[Chronological Splits]
    F --> G[Model Training]
    G --> H[Validation and Test Evaluation]
    H --> I[Model Bundles]
    I --> J[Production Model Registry]
    J --> K[FastAPI Model Service]
    K --> L[Streamlit Dashboard]
    K --> M[Prediction SQLite DB]
    M --> N[Delayed Labeling Job]
    M --> O[Monitoring and Drift Reports]
    P[CSV Replay / MT5 Provider] --> Q[Rolling Candle Buffer]
    Q --> R[Freshness and Quality Gates]
    R --> K
```

Live production path:

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Provider as CSV/MT5 Provider
    participant Buffer as Candle Buffer
    participant Model as ModelService
    participant DB as SQLite

    Client->>API: POST /forecast/live
    API->>Provider: fetch 5m/15m/1h candles
    Provider-->>API: normalized candles
    API->>Buffer: update and validate windows
    Buffer-->>API: fresh model-ready candle windows
    API->>Model: build features, scale, infer
    Model-->>API: raw prediction + transforms
    API->>DB: persist forecast row + input snapshot
    API-->>Client: forecast response
```

Streaming path:

```text
GET /forecast/stream
-> repeated live forecast loop
-> server-sent event per forecast
-> each successful event persisted to SQLite
```

---

## Repository Layout

```text
configs/
  data/data_config.yaml                  # data source/timeframe configuration
  volatility/volatility_features.yaml    # feature and target settings
  runtime/freshness.yaml                 # live candle freshness/retention policy

data/
  raw/                                   # local raw CSV files, gitignored
  features/                              # generated feature parquet files, gitignored
  sequences/                             # generated x/y numpy arrays, gitignored
  splits/                                # chronological split indices, gitignored
  runtime/                               # SQLite DB and input snapshots, gitignored

artifacts/
  model_bundles/<model>/                 # deployment-ready model contracts
  model_registry/registry.json           # champion/candidate/archive registry
  evaluation/                            # metrics, predictions, diagnostics

reports/pipeline_visualizations/
  raw/                                   # raw data plots
  features/                              # feature and target diagnostics
  sequences/                             # sequence shape/target reports
  training/                              # training dynamics
  evaluation/                            # model comparison plots

src/
  api/                                   # FastAPI service, routers, schemas, services
  data/                                  # validation, split, scaler utilities
  evaluation/                            # metrics, model comparison, reporting, plots
  features/                              # feature/target engineering modules
  inference/                             # script inference utilities
  labeling/                              # delayed label rebuilding
  market_data/                           # provider abstraction, CSV replay, MT5
  model_registry/                        # registry loading, promotion, rollback
  models/                                # model classes and YAML configs
  monitoring/                            # latency, live metrics, drift, reports
  pipelines/                             # feature and visualization pipelines
  preprocessing/                         # leakage-safe scaling
  sequence/                              # multi-timeframe sequence builders
  storage/                               # SQLite migrations and repository
  streaming/                             # candle buffer, freshness, stream state
  training/                              # model training entrypoints and trainer
  utils/                                 # logging and env helpers
  webapp/                                # Streamlit dashboard

test/
  api/
  data/
  labeling/
  model_registry/
  storage/
  streaming/
```

---

## Data And Feature Pipeline

The offline pipeline starts from OHLCV market data and creates model-ready feature arrays.

Pipeline entrypoint:

```text
python -m src.pipelines.build_feature_pipeline
```

Main preprocessing responsibilities:

- Parse timestamps.
- Normalize time ordering.
- Remove duplicate candle timestamps.
- Validate numeric OHLCV.
- Reject invalid OHLC structure.
- Build timeframe-specific feature tables.
- Preserve causality for future target construction.

Feature families:

```text
open, high, low, close, volume
log_return
rv_12, std_12, parkinson_12
rv_24, std_24, parkinson_24
rv_48, std_48, parkinson_48
ret_1, ret_3, ret_6, ret_12
```

The current production feature count is:

```text
19
```

Feature configuration:

```text
configs/volatility/volatility_features.yaml
```

Key generated artifacts:

```text
data/features/<timeframe>/features_<timeframe>.parquet
```

Visual reports:

![Raw close timeseries](reports/pipeline_visualizations/raw/5m/raw_close_timeseries.png)

![Raw close distribution](reports/pipeline_visualizations/raw/5m/raw_close_distribution.png)

![Feature correlation matrix](reports/pipeline_visualizations/features/5m/feature_correlation_matrix.png)

![Volatility features](reports/pipeline_visualizations/features/5m/volatility_features_timeseries.png)

---

## Target Methodology

The model predicts log-relative future realized volatility:

```text
y_t = log(future_RV_t,H + eps) - log(current_RV_t + eps)
```

Where:

```text
future_RV_t,H = realized volatility over the next H bars
current_RV_t  = current/reference realized volatility at prediction time
H             = 48 bars on the 5m master timeframe
```

Production horizon:

```text
48 x 5m = 240 minutes = 4 hours
```

Model output is raw log-relative volatility. API and app also expose:

```text
volatility_ratio      = exp(raw_prediction)
volatility_change_pct = (exp(raw_prediction) - 1) * 100
```

Regime classification:

```text
expansion   : volatility_change_pct > threshold
contraction : volatility_change_pct < -threshold
neutral     : otherwise
```

Neutral threshold:

```text
XAU_VOLATILITY_REGIME_NEUTRAL_PCT
```

Target diagnostics:

![Target distribution](reports/pipeline_visualizations/features/5m/target_distribution.png)

![Target timeseries](reports/pipeline_visualizations/features/5m/target_timeseries.png)

---

## Sequence Contract

Sequence builder:

```text
python -m src.sequence.builders.multi_time_frame_builder
```

Generated arrays:

```text
data/sequences/x_5m.npy
data/sequences/x_15m.npy
data/sequences/x_1h.npy
data/sequences/y.npy
data/sequences/timestamps.npy
data/sequences/feature_columns.json
data/sequences/metadata.json
```

Single-stream model input:

```text
x_5m: 64 x 19
```

Multi-branch model input:

```text
x_5m : 64 x 19
x_15m: 32 x 19
x_1h : 16 x 19
```

Raw candle minimums for live feature construction:

```text
5m  : 64 model bars + 48 feature warmup = 112 candles
15m : 32 model bars + 48 feature warmup = 80 candles
1h  : 16 model bars + 48 feature warmup = 64 candles
```

Production retention safety margins:

```text
5m  : 240 candles
15m : 160 candles
1h  : 120 candles
```

Configured in:

```text
configs/runtime/freshness.yaml
```

Sequence reports:

![Sequence target distribution](reports/pipeline_visualizations/sequences/sequence_target_distribution.png)

![Sequence target sample](reports/pipeline_visualizations/sequences/sequence_target_sample.png)

---

## Modeling Methodology

Implemented models:

| Model | Input | Role |
|---|---|---|
| LSTM | 5m | recurrent baseline |
| GRU | 5m | lighter recurrent baseline |
| TCN | 5m | temporal convolution baseline |
| Transformer | 5m | attention baseline |
| MultiBranch LSTM | 5m + 15m + 1h | multi-timeframe recurrent model |
| Bidirectional MultiBranch LSTM | 5m + 15m + 1h | current champion |

Default pipeline model list in `main.py`:

```text
transformer
multibranch_lstm
bidirectional_multibranch_lstm
tcn
```

Training entrypoints:

```text
src/training/train_transformer.py
src/training/train_multibranch_lstm.py
src/training/train_bidirectional_multibranch_lstm.py
src/training/train_tcn.py
src/training/train_lstm.py
src/training/train_gru.py
```

Training loop:

```text
src/training/engine/trainer.py
```

Model configs:

```text
src/models/*.yaml
```

Training dynamics:

![Validation loss by model](reports/pipeline_visualizations/training/validation_loss_by_model.png)

---

## Evaluation And Benchmarking

Evaluation entrypoint:

```text
python -m src.evaluation.run_evaluation --model-name <model> --split validation
python -m src.evaluation.run_evaluation --model-name <model> --split test
```

Model comparison:

```text
python -m src.evaluation.model_comparison --models transformer multibranch_lstm bidirectional_multibranch_lstm tcn
```

Metrics:

- MAE
- MSE
- RMSE
- R2
- Pearson correlation
- Spearman correlation
- volatility direction accuracy
- bias
- residual standard deviation
- prediction distribution
- target distribution
- residual distribution

Comparison artifacts:

```text
artifacts/evaluation/model_comparison_validation.csv
artifacts/evaluation/model_comparison_test.csv
artifacts/evaluation/final_model_report.json
```

Evaluation plots:

![RMSE by model](reports/pipeline_visualizations/evaluation/rmse_by_model.png)

![MAE by model](reports/pipeline_visualizations/evaluation/mae_by_model.png)

![Correlation by model](reports/pipeline_visualizations/evaluation/correlation_by_model.png)

![Direction accuracy by model](reports/pipeline_visualizations/evaluation/volatility_direction_accuracy_by_model.png)

---

## Model Bundles And Registry

Deployment bundles:

```text
artifacts/model_bundles/<model_name>/
  metadata.json
  model.pt
  model_config.yaml
  scaler.joblib
  feature_columns.json
  target_spec.json
```

The API loads all production-critical contracts from the bundle:

- architecture config
- checkpoint weights
- scaler
- feature column order
- target spec
- sequence window config
- metrics
- model version/hash

Formal model registry:

```text
artifacts/model_registry/registry.json
```

Registry modules:

```text
src/model_registry/registry.py
src/model_registry/promotion.py
src/model_registry/schemas.py
```

Registry states:

```text
champion  : default production model
candidate : next model under review
archived  : retained but not active
```

The API resolves `"champion"` through the registry. `.env` configures paths and runtime defaults, but the production model contract is the registry.

---

## Live Market Data And Streaming

Market data provider abstraction:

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

Normalized candle schema:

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
  "source": "mt5"
}
```

Supported providers:

- `csv_replay`: safe replay testing from local CSV files.
- `mt5`: MetaTrader5 runtime connector when the `MetaTrader5` package and terminal are available.

CSV replay `.env` example:

```text
XAU_MARKET_DATA_PROVIDER=csv_replay
XAU_CSV_REPLAY_PATHS=5m=data/raw/xau_5m.csv;15m=data/raw/xau_15m.csv;1h=data/raw/xau_1h.csv
```

MT5 `.env` example:

```text
XAU_MARKET_DATA_PROVIDER=mt5
XAU_MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
XAU_MT5_LOGIN=12345678
XAU_MT5_PASSWORD=your-password
XAU_MT5_SERVER=Broker-Demo
XAU_MT5_USE_CLOSED_CANDLES=true
```

MT5 workflow requirements:

```text
1. Install MetaTrader 5 desktop terminal.
2. Open a broker demo or live account.
3. Log in inside the terminal, or provide XAU_MT5_LOGIN/PASSWORD/SERVER.
4. Confirm the broker's gold symbol name, such as XAUUSD, XAUUSDm, GOLD, or XAUUSD.a.
5. Keep the terminal running while the API is running.
6. Set XAU_MARKET_DATA_PROVIDER=mt5.
7. Use /market/provider/status before /forecast/live.
```

The Python `MetaTrader5` package talks to the local MT5 terminal. It does not fetch broker data from the internet by itself. In practice, you usually need a logged-in demo or live account. Some terminals expose a small amount of public history before login, but production use should assume a valid broker session is required.

The MT5 provider fetches closed candles by default (`XAU_MT5_USE_CLOSED_CANDLES=true`). This avoids sending the still-forming current candle into the model.

In live MT5 mode, the API process is not a broker server. It is a local client of the running MT5 terminal. The terminal handles broker connectivity, account authorization, and market-history access. The API asks the terminal for recent bars, normalizes them into the internal candle schema, and then passes those candles into the same buffer and feature-building path used by CSV replay. That keeps live and replay behavior aligned.

The broker symbol name is not standardized. One broker may expose gold as `XAUUSD`, another as `XAUUSDm`, `GOLD`, or `XAUUSD.a`. Always call `/market/provider/status` before live forecasting. If the provider is degraded, fix terminal login, server connection, or symbol naming before running `/forecast/live`.

Rolling live buffer:

```text
src/streaming/candle_buffer.py
src/streaming/freshness.py
src/streaming/scheduler.py
src/streaming/stream_state.py
```

The buffer rejects live prediction if:

- required timeframe is missing
- candle count is insufficient
- latest candle is stale
- latest candle is incomplete
- timestamps are non-monotonic
- duplicate timestamps exist
- OHLCV values are invalid

Freshness policy:

```text
5m  stale after 10 minutes
15m stale after 30 minutes
1h  stale after 120 minutes
```

Production live forecast:

```text
POST /forecast/live
```

Server-sent event stream:

```text
GET /forecast/stream?symbol=XAUUSD&model_name=champion&source=mt5&interval_seconds=60&iterations=0
```

`iterations=0` keeps the stream open. Each successful stream event is persisted to SQLite like a normal live forecast.

The stream endpoint is intended for dashboards, monitoring workers, and downstream services that need continuous forecasts. It emits server-sent events rather than WebSockets, which keeps the first production streaming path simple: normal HTTP clients can subscribe, reconnect, and process one JSON forecast event at a time.

---

## Inference And API Layer

FastAPI package:

```text
src/api/
```

Important files:

```text
src/api/app.py
src/api/config.py
src/api/schemas.py
src/api/services/model_loader.py
src/api/services/live_forecast.py
src/api/services/live_features.py
src/api/routers/
src/api/middleware/
```

Middleware:

- request IDs
- latency headers
- structured request logs
- API key authentication
- in-memory rate limiting

Authentication:

```text
XAU_API_KEY        # API-side expected key
XAU_WEBAPP_API_KEY # dashboard-side key sent as X-API-Key
```

Public/help endpoints:

```text
GET /health
GET /health/deep
GET /help/endpoints
```

Registry/model endpoints:

```text
GET  /registry
GET  /registry/champion
GET  /models
GET  /models/{model_name}
POST /models/{model_name}/warmup
POST /models/{model_name}/reload
POST /admin/registry/promote
POST /admin/registry/rollback
```

Prediction endpoints:

```text
POST /predict
POST /predict/batch
POST /predict/sequence-index
GET  /predict/from-candles/example
POST /predict/from-candles
POST /forecast/live
GET  /forecast/stream
```

Market endpoints:

```text
GET  /market/provider/status
GET  /market/buffer/status
POST /market/buffer/refresh
GET  /market/buffer/latest
```

Monitoring endpoints:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

---

## Persistent Prediction Store

SQLite DB:

```text
data/runtime/predictions.db
```

Storage package:

```text
src/storage/database.py
src/storage/prediction_repository.py
src/storage/schemas.py
src/storage/migrations/001_predictions.sql
```

Prediction table records:

- prediction ID
- created timestamp
- symbol
- model name/version/hash
- source
- horizon
- raw prediction
- volatility ratio
- volatility percent change
- regime
- actual target after label maturity
- error, absolute error, squared error
- request ID
- latency field
- input snapshot path

Input snapshots:

```text
data/runtime/input_snapshots/
```

This provides queryable forecast history, request debugging, delayed labels, and live monitoring.

SQLite is used as the first production persistence layer because it requires no external service and is included with Python through `sqlite3`. There is nothing to install with pip for SQLite. For a single-machine research or pilot deployment, this is enough to track forecasts, delayed labels, and drift. For multi-worker or server deployments, the same repository pattern should later move to Postgres or TimescaleDB.

Every successful `/forecast/live` response and every successful `/forecast/stream` forecast event creates one row. Initially the row has no `actual_target` because the forecast horizon has not completed yet. After the delayed label job runs, that same row is updated with the realized target and error metrics. This turns the live system from a pure predictor into an auditable measurement loop.

---

## Delayed Labeling

Delayed labels are required because the target is only known after the future horizon completes.

Labeling package:

```text
src/labeling/delayed_labeler.py
src/labeling/target_rebuilder.py
src/labeling/jobs.py
```

Workflow:

```text
prediction at time T
-> wait until T + 240 minutes
-> fetch baseline and future 5m candles
-> compute current realized volatility
-> compute future realized volatility
-> rebuild log-relative target
-> update SQLite row
-> calculate error, absolute error, squared error
```

Run through API:

```text
POST /admin/labels/run
```

---

## Monitoring And Drift

Monitoring package:

```text
src/monitoring/latency.py
src/monitoring/live_metrics.py
src/monitoring/drift.py
src/monitoring/reference_stats.py
src/monitoring/reports.py
```

Current monitoring covers:

- route latency
- live prediction count
- label coverage
- raw prediction distribution
- transformed percent-change distribution
- regime frequency
- labeled MAE/RMSE/bias
- direction accuracy after labels are available
- basic drift warnings

Feature reference drift is intentionally marked as not configured until training-time reference statistics are exported. Prediction and residual monitoring are active through SQLite.

---

## Streamlit Operations App

App package:

```text
src/webapp/app.py
src/webapp/api_client.py
src/webapp/README.md
```

The app is a REST client. It does not load model checkpoints directly.

Tabs:

| Tab | Purpose |
|---|---|
| Inference | stored sequence and feature-window predictions |
| Live Candles | provider status, buffer refresh/status, live forecast, SSE URL, manual candle payload |
| Models & Ops | health, registry, warmup/reload, model metrics, promotion/rollback |
| Monitoring | SQLite prediction history, label coverage, drift, delayed label job |
| Contract | model target, feature columns, window sizes, version/hash |
| API Guide | renders `/help/endpoints` |
| Reports | browse local PNG/CSV report artifacts |

Live Candles tab operational flow:

```text
check provider status
-> refresh buffer
-> inspect buffer status
-> run live forecast
-> use SSE URL for continuous forecast stream
```

---

## Configuration

Create local config:

```powershell
Copy-Item .env.example .env
```

Main `.env` variables:

| Variable | Purpose |
|---|---|
| `XAU_API_HOST` | API host |
| `XAU_API_PORT` | API port |
| `XAU_API_KEY` | optional API key |
| `XAU_WEBAPP_API_BASE_URL` | API URL used by dashboard |
| `XAU_WEBAPP_API_KEY` | dashboard API key |
| `XAU_MODEL_REGISTRY_PATH` | model registry path |
| `XAU_ARTIFACT_ROOT` | model bundle root |
| `XAU_SEQUENCE_ROOT` | sequence array root |
| `XAU_FRESHNESS_CONFIG_PATH` | live freshness policy |
| `XAU_MARKET_DATA_PROVIDER` | `csv_replay` or `mt5` |
| `XAU_CSV_REPLAY_PATHS` | semicolon-separated replay files |
| `XAU_PREDICTION_DB_PATH` | SQLite prediction DB |
| `XAU_VOLATILITY_REGIME_NEUTRAL_PCT` | neutral regime threshold |

API key rule:

```text
XAU_API_KEY and XAU_WEBAPP_API_KEY must match when auth is enabled.
Leave both empty for local no-auth mode.
```

---

## Runbooks

Install:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
```

Run full training/evaluation pipeline:

```powershell
venv\Scripts\python.exe main.py
```

Run API:

```powershell
venv\Scripts\python.exe -m src.api
```

Run Streamlit:

```powershell
venv\Scripts\streamlit.exe run src\webapp\app.py
```

Run Docker stack:

```powershell
docker compose up --build api webapp
```

Useful API calls:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/market/provider/status?symbol=XAUUSD&timeframe=5m&source=csv_replay"

Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/forecast/live `
  -ContentType "application/json" `
  -Body '{"symbol":"XAUUSD","model_name":"champion","source":"csv_replay","refresh_buffer":true}'
```

---

## Testing

Run tests:

```powershell
venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Compile smoke:

```powershell
venv\Scripts\python.exe -m py_compile src\api\app.py src\webapp\app.py
```

Test coverage includes:

- API endpoint contract documentation
- model registry contract
- sequence causality and shape checks
- scaler leakage checks
- offline/live feature parity
- candle buffer freshness and quality checks
- prediction repository storage
- delayed target rebuilding

---

## Production Status And Roadmap

Implemented:

- offline feature pipeline
- causal multi-timeframe sequence pipeline
- train/validation/test evaluation
- model comparison reports
- model bundles
- formal model registry
- FastAPI inference service
- Streamlit operations dashboard
- CSV replay and MT5 provider abstraction
- rolling candle buffer
- live forecast endpoint
- SSE forecast stream
- SQLite prediction store
- delayed labeling job
- live monitoring and drift reports
- Docker runtime files
- environment-driven configuration

Recommended next development:

1. Add CI for tests, API smoke, Docker build, and Streamlit smoke.
2. Persist training reference feature statistics for strict feature-drift checks.
3. Move runtime prediction DB from SQLite to Postgres/TimescaleDB for multi-worker deployment.
4. Add broker WebSocket provider and order/execution integration guardrails.
5. Add alerting for stale data, drift warnings, and failed label jobs.
6. Add model promotion approval workflow and immutable registry versions.
7. Add forecast uncertainty intervals or ensemble confidence bands.
8. Add live replay simulator for end-to-end provider -> buffer -> forecast -> label -> monitoring validation.
