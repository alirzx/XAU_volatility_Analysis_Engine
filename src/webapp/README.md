# XAU Volatility Forecasting Web App

Streamlit operations dashboard for the XAUUSD volatility forecasting API.

The app is intentionally a REST client. It does not load PyTorch checkpoints, scalers, or local model artifacts directly. All inference and operations go through FastAPI.

---

## Role In The Platform

```text
FastAPI service
-> Streamlit REST client
-> inference controls
-> live market controls
-> registry operations
-> monitoring dashboards
-> report browser
```

The dashboard is designed for:

- local research inspection
- model contract review
- live forecast smoke testing
- market provider readiness checks
- rolling buffer operations
- production monitoring
- delayed-label job execution

In production use, the app should be treated as an operator console. It helps a user verify that the API is healthy, the correct model is active, the market-data provider is connected, the rolling candle buffer is fresh, and live predictions are being persisted and monitored.

---

## Run

Start the API first:

```powershell
venv\Scripts\python.exe -m src.api
```

Then start Streamlit:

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

If launching outside repository root:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\streamlit.exe run src\webapp\app.py
```

---

## Configuration

The sidebar defaults are read from `.env`:

```text
XAU_WEBAPP_API_BASE_URL=http://127.0.0.1:8000
XAU_WEBAPP_API_KEY=
XAU_WEBAPP_HOST=0.0.0.0
XAU_WEBAPP_PORT=8501
XAU_MARKET_DATA_PROVIDER=csv_replay
```

Create local config:

```powershell
Copy-Item .env.example .env
```

API key rule:

```text
XAU_API_KEY and XAU_WEBAPP_API_KEY must match when API auth is enabled.
Leave both empty for local no-auth mode.
```

The app sends:

```text
X-API-Key: <XAU_WEBAPP_API_KEY>
```

---

## App Structure

Main files:

```text
src/webapp/app.py
src/webapp/api_client.py
src/webapp/README.md
```

Dashboard tabs:

```text
Inference
Live Candles
Models & Ops
Monitoring
Contract
API Guide
Reports
```

---

## Connection Sidebar

Controls:

```text
Base URL
API Key
Model selector
```

Startup calls:

```text
GET /health
GET /health/deep
GET /registry/champion
GET /models
```

The model selector defaults to the registry champion when available.

---

## Inference Tab

Modes:

```text
Stored sequence index
Feature-window JSON
```

Stored sequence mode:

```text
POST /predict/sequence-index
```

The index is a row in:

```text
data/sequences/*.npy
```

It is historical diagnostic data, not live market data. The API can return both prediction and actual target for this mode.

Feature-window mode:

```text
POST /predict
```

Use this when another service has already built the exact training-compatible tensors.

Displayed output:

- raw model prediction
- volatility regime
- transformed volatility ratio
- transformed volatility percent change
- actual target when available
- raw error when available
- request ID
- raw-space bar chart
- market-interpretation bar chart
- session prediction history
- sequence range diagnostic
- full API JSON response

---

## Live Candles Tab

This tab supports the production live-market workflow and manual debugging.

Production endpoints:

```text
GET  /market/provider/status
POST /market/buffer/refresh
GET  /market/buffer/status
POST /forecast/live
GET  /forecast/stream
```

Manual endpoint:

```text
GET  /predict/from-candles/example
POST /predict/from-candles
```

Operational flow:

```text
check provider status
-> refresh rolling buffer
-> inspect buffer status
-> run live forecast
-> use SSE stream URL for continuous forecast clients
```

Provider status verifies whether the selected provider can return a latest candle.

Live forecast calls the API to:

```text
fetch provider candles
-> update rolling buffer
-> validate freshness and OHLCV quality
-> build live features
-> run model inference
-> persist forecast to SQLite
```

For MT5 live mode, the machine running the API needs:

```text
MetaTrader 5 desktop terminal installed
MetaTrader5 Python package installed in the venv
broker demo/live account logged in, or login/server/password in .env
correct broker-specific gold symbol name
terminal running while the API is running
```

Use `Provider Status` first. A degraded response usually means the terminal is
closed, the account is not connected, the symbol name is wrong, or MT5 is not
authorized.

The Streamlit app does not connect to MT5 directly. It asks the API to check MT5
provider readiness. This keeps broker credentials and terminal interaction in
the backend service, while the dashboard only displays readiness, forecast, and
monitoring results.

SSE stream URL example:

```text
/forecast/stream?symbol=XAUUSD&model_name=champion&source=mt5&interval_seconds=60&iterations=0
```

`iterations=0` keeps the stream open.

Manual raw candle payload remains useful for testing third-party feed adapters before wiring them into `src/market_data`.

Default live requirements:

```text
5m  : 112 candles minimum, 240 retained
15m : 80 candles minimum, 160 retained
1h  : 64 candles minimum, 120 retained
```

Freshness policy:

```text
configs/runtime/freshness.yaml
```

---

## Models & Ops Tab

Endpoints:

```text
GET  /health
GET  /health/deep
GET  /registry
GET  /registry/champion
GET  /models
POST /models/{model_name}/warmup
POST /models/{model_name}/reload
POST /admin/registry/promote
POST /admin/registry/rollback
```

Displays:

- API status
- deep health status
- route latency summary
- registry champion/candidate/archive state
- model performance cards
- model comparison tables
- model warmup control
- model reload control
- guarded registry promotion/rollback controls

Promotion changes the registry champion used by default production requests. Use it only after validation/test review.

---

## Monitoring Tab

Endpoints:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

Displays:

- SQLite prediction-store row count
- label coverage
- recent forecast rows
- raw prediction distribution
- volatility percent-change distribution
- drift warnings
- labeled MAE/RMSE/bias
- delayed-label job controls

The delayed-label job is useful after the forecast horizon has matured. For the current target, that means predictions become labelable after 240 minutes.

The monitoring tab reads from the SQLite prediction store. New forecasts appear
there after `/forecast/live` or `/forecast/stream` produces successful events.
Rows start as unlabeled and become labeled after the delayed-label job can fetch
the future candles required to rebuild the target.

---

## Contract Tab

Endpoint:

```text
GET /models/{model_name}
```

Displays:

- model type
- feature count
- model version
- model hash
- target definition
- horizon bars/minutes
- sequence config
- full target spec
- full feature column order

Use this tab to verify the deployed API is using the same feature and target contract expected by training.

---

## API Guide Tab

Endpoint:

```text
GET /help/endpoints
```

Displays service-owned endpoint documentation:

- authentication rule
- endpoint purpose
- expected input
- output contract
- operational notes

This keeps the dashboard help aligned with the API instead of duplicating stale text in the app.

---

## Reports Tab

Browses local generated artifacts under:

```text
reports/pipeline_visualizations/
```

Supported files:

- PNG plots
- CSV tables

Examples:

- raw close distribution
- raw OHLC boxplot
- feature correlation matrix
- target distribution
- sequence target distribution
- training validation loss
- model comparison metrics

---

## API Client Methods

Client file:

```text
src/webapp/api_client.py
```

Supported methods:

```text
health()
deep_health()
endpoint_help()
registry()
registry_champion()
list_models()
model_metadata(model_name)
warmup_model(model_name)
reload_model(model_name)
provider_status(source, symbol, timeframe)
buffer_status(symbol, model_name)
refresh_buffer(symbol, model_name, source)
latest_buffer(symbol, model_name)
live_forecast(symbol, model_name, source, refresh_buffer)
forecast_stream_url(symbol, model_name, source, refresh_buffer, interval_seconds, iterations)
monitoring_live(limit)
monitoring_drift(limit)
monitoring_performance(limit)
label_status()
run_label_job(limit, source)
promote_model(model_name, reason)
rollback_registry(reason)
candle_example(model_name)
predict_sequence_index(index, model_name)
predict(payload)
predict_from_candles(payload)
```

---

## Docker

Run API and web app:

```powershell
Copy-Item .env.example .env
docker compose up --build api webapp
```

Open:

```text
API    : http://127.0.0.1:8000
Web app: http://127.0.0.1:8501
```

---

## Smoke Checks

Compile:

```powershell
venv\Scripts\python.exe -m py_compile src\webapp\app.py src\webapp\api_client.py
```

Run tests:

```powershell
venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

Check API connection from UI:

```text
Sidebar should show Connected: ok.
```

Check live setup:

```text
Live Candles -> Provider Status -> Refresh Buffer -> Buffer Status -> Run Live Forecast
```

---

## Operational Notes

- The dashboard does not run training.
- The dashboard does not load model checkpoints.
- Live forecast history is persisted by the API in SQLite, not by Streamlit session state.
- Session prediction history in the Inference tab is local to the Streamlit session.
- Provider-backed live forecast is the production path.
- Manual raw-candle JSON is for debugging and external feed adapter tests.
