# XAU Volatility Forecasting Web App

Streamlit dashboard for API-driven XAUUSD volatility inference, model diagnostics, operational controls, and local report browsing.

The web app is intentionally a REST client. It does not load PyTorch checkpoints or scalers directly; all inference goes through the FastAPI service.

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

If launching outside the repository root:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\streamlit.exe run src\webapp\app.py
```

---

## Connection Sidebar

The sidebar controls:

```text
Base URL
API Key
Model selector
```

Default API URL:

```text
http://127.0.0.1:8000
```

If the API runs with:

```text
XAU_API_KEY
```

set the same value in:

```text
XAU_WEBAPP_API_KEY
```

or enter the same key in the sidebar. The app sends it as:

```text
X-API-Key
```

For local unauthenticated mode, leave both values empty.

The default sidebar values come from `.env`:

```text
XAU_WEBAPP_API_BASE_URL=http://127.0.0.1:8000
XAU_WEBAPP_API_KEY=
XAU_WEBAPP_HOST=0.0.0.0
XAU_WEBAPP_PORT=8501
```

Create local config from the template:

```powershell
Copy-Item .env.example .env
```

---

## Tabs

### Inference

Supports:

- `Stored sequence index`
- `Feature-window JSON`

Stored sequence mode calls:

```text
POST /predict/sequence-index
```

Feature-window mode calls:

```text
POST /predict
```

The result panel shows:

- raw model prediction
- volatility regime
- transformed volatility ratio
- transformed volatility percent change
- target/error when the API has an actual target
- request ID
- raw-space chart
- market-interpretation chart
- session prediction history with separate raw and percent-change charts
- sequence-range diagnostics for checking prediction/target alignment over stored samples
- full API response

Regime labels come from the API response. The neutral band is configured by:

```text
XAU_VOLATILITY_REGIME_NEUTRAL_PCT
```

### Live Candles

Uses:

```text
POST /forecast/live
GET  /forecast/stream
GET  /market/provider/status
GET  /market/buffer/status
POST /market/buffer/refresh
GET  /predict/from-candles/example
POST /predict/from-candles
```

The provider-backed live forecast panel is the production path. It requests the
API to fetch candles from the configured market-data provider, refresh the
rolling buffer, validate candle quality/freshness, build features, and predict.
It also exposes provider readiness and a server-sent event stream URL for
real-time clients.

The manual raw-candle panel remains available for debugging external feeds. The
`Load API Example Payload` button requests a valid payload from the API with
enough candles for the selected model.

For real market use, replace the generated candles with real OHLCV history from a broker/feed. The endpoint requires valid ISO timestamps and enough raw candles for rolling features plus model windows.

Minimum default multi-branch history:

```text
5m  : 112 candles minimum, 240 retained by default
15m : 80 candles minimum, 160 retained by default
1h  : 64 candles minimum, 120 retained by default
```

Freshness defaults are configured in:

```text
configs/runtime/freshness.yaml
```

The live forecast path rejects stale, incomplete, invalid, missing, or
insufficient candle data before running the model.

### Models & Ops

Uses:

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
- formal registry champion/candidate/archive state
- default champion model
- API version
- route latency summary
- model metric cards
- comparison tables
- warmup/reload controls
- guarded promotion/rollback controls

### Monitoring

Uses:

```text
GET  /monitoring/live
GET  /monitoring/drift
GET  /monitoring/performance
GET  /monitoring/label-status
POST /admin/labels/run
```

Displays:

- SQLite prediction-store counts
- label coverage
- recent live forecast rows
- raw and transformed prediction distributions
- drift warnings
- labeled MAE/RMSE/bias after labels mature
- delayed-label job controls

### Contract

Uses:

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
- sequence window config
- full feature column order

### API Guide

Uses:

```text
GET /help/endpoints
```

Displays grouped endpoint explanations directly from the API service:

- authentication rules
- purpose of each endpoint
- expected input contract
- output contract
- operational notes for sequence and live-candle inference

### Reports

Browses local generated artifacts under:

```text
reports/pipeline_visualizations/
```

Supported report types:

- PNG plots
- CSV tables

Examples:

- raw close distribution
- feature correlation matrix
- sequence target distribution
- training validation loss
- model comparison metrics

---

## API Client

The dashboard client lives in:

```text
src/webapp/api_client.py
```

Supported methods:

```text
health()
deep_health()
list_models()
model_metadata(model_name)
warmup_model(model_name)
reload_model(model_name)
buffer_status(symbol, model_name)
refresh_buffer(symbol, model_name, source)
latest_buffer(symbol, model_name)
live_forecast(symbol, model_name, source, refresh_buffer)
provider_status(source, symbol, timeframe)
forecast_stream_url(symbol, model_name, source, refresh_buffer, interval_seconds, iterations)
monitoring_live(limit)
monitoring_drift(limit)
monitoring_performance(limit)
label_status()
run_label_job(limit, source)
registry()
registry_champion()
promote_model(model_name, reason)
rollback_registry(reason)
endpoint_help()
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

The web app container mounts:

```text
./reports:/app/reports:ro
```

---

## Smoke Checks

Compile the app:

```powershell
venv\Scripts\python.exe -m py_compile src\webapp\app.py src\webapp\api_client.py
```

Run all tests:

```powershell
venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

---

## Operational Notes

- The dashboard does not persist prediction history across app restarts.
- Live-candle payloads are JSON text for now; CSV upload and broker connectors are natural next steps.
- Model warmup/reload controls call the API; they do not mutate artifacts.
- Report browsing depends on local `reports/pipeline_visualizations` existing.
