# XAUUSD Volatility Forecasting Engine

Production-oriented research and inference system for forecasting **future realized volatility of XAUUSD** with leakage-safe multi-timeframe data pipelines, deep sequence models, a FastAPI inference service, and a Streamlit dashboard.

The current production default model is:

```text
bidirectional_multibranch_lstm
```

It consumes synchronized 5m, 15m, and 1h feature windows and predicts relative future realized volatility over the next 4 hours.

---

## System Workflow

```text
Raw OHLCV CSVs
    |
    v
Cleaning + validation + gap analysis
    |
    v
Feature engineering
    - log returns
    - realized volatility
    - rolling std
    - Parkinson volatility
    - return momentum
    |
    v
Target engineering
    y = log(future_RV) - log(current_RV)
    |
    v
Causal sequence builder
    x_5m  -> 64 x 19
    x_15m -> 32 x 19
    x_1h  -> 16 x 19
    |
    v
Chronological splits
    train / validation / test
    |
    v
Model training
    LSTM, GRU, TCN, Transformer,
    MultiBranch LSTM, Bidirectional MultiBranch LSTM
    |
    v
Evaluation + diagnostics + plots
    - validation and test metrics
    - model comparison CSVs
    - final model report
    |
    v
Model bundle export
    checkpoint + scaler + config + feature contract
    |
    v
FastAPI inference service
    - request IDs
    - optional API-key auth
    - rate limiting
    - model version/hash
    - prediction audit log
    |
    v
Streamlit dashboard
```

Current comparison artifacts:

```text
artifacts/evaluation/model_comparison_validation.csv
artifacts/evaluation/model_comparison_test.csv
artifacts/evaluation/final_model_report.json
```

---

## Target Definition

The model predicts log-relative future realized volatility:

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

The raw model output is intentionally kept in log-relative space for training stability. For API and dashboard interpretation it is transformed into:

```text
volatility_ratio      = exp(raw_output)
volatility_change_pct = (exp(raw_output) - 1) * 100
```

Example:

```text
raw_output = 0.50
ratio      = exp(0.50) = 1.65x
pct change = +64.9%
```

This means the model expects future realized volatility to be about 1.65 times current realized volatility.

---

## Input Contract

Feature count:

```text
19 features
```

Feature columns:

```text
open, high, low, close, volume,
log_return,
rv_12, std_12, parkinson_12,
rv_24, std_24, parkinson_24,
rv_48, std_48, parkinson_48,
ret_1, ret_3, ret_6, ret_12
```

Single-stream models use:

```text
x_5m: 64 x 19
```

Multi-branch models use:

```text
x_5m : 64 x 19
x_15m: 32 x 19
x_1h : 16 x 19
```

The current saved sequence artifacts are:

```text
data/sequences/x_5m.npy
data/sequences/x_15m.npy
data/sequences/x_1h.npy
data/sequences/y.npy
data/sequences/timestamps.npy
```

Chronological split contract:

```text
train: 0      -> 84160
val  : 84161  -> 102195
test : 102196 -> 120230
```

Stored sequence index mode in the API/web app reads directly from these arrays. For example, sequence index `5` means the sixth historical sequence sample. It is real historical data, but it is in the training region. Use `102196+` for test-region inspection.

---

## Models

Implemented models:

| Model | Input Type | Status |
|---|---:|---|
| LSTM | single 5m stream | training supported |
| GRU | single 5m stream | training supported |
| TCN | single 5m stream | training supported |
| Transformer | single 5m stream | training supported |
| MultiBranch LSTM | 5m + 15m + 1h | training supported |
| Bidirectional MultiBranch LSTM | 5m + 15m + 1h | production default |

Current validation benchmark from the latest available run:

| Model | MAE | RMSE | R2 | Corr | Spearman | Vol Direction Acc | Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| bidirectional_multibranch_lstm | 0.2390 | 0.3158 | 0.6104 | 0.7848 | 0.7877 | 0.8770 | 0.0092 |
| multibranch_lstm | 0.2411 | 0.3191 | 0.6024 | 0.7792 | 0.7825 | 0.8775 | 0.0077 |
| tcn | 0.2952 | 0.3843 | 0.4233 | 0.6571 | 0.6549 | 0.8659 | -0.0205 |
| transformer | 0.3041 | 0.3971 | 0.3840 | 0.6350 | 0.6340 | 0.8593 | -0.0425 |

---

## Model Bundle Contract

Each deployment-ready model is exported under:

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

The API uses this bundle to load:

- model architecture
- checkpoint weights
- train-fitted scaler
- input feature order
- sequence windows
- target definition
- evaluation metrics

---

## Repository Structure

```text
configs/
  data/
  volatility/

data/
  raw/
  features/
  sequences/
  splits/

artifacts/
  models/
  model_bundles/
  evaluation/
  training/

reports/
  pipeline_visualizations/

src/
  api/
  data/
  evaluation/
  features/
  inference/
  models/
  pipelines/
  preprocessing/
  sequence/
  training/
  utils/
  webapp/

test/
```

---

## Run Full Pipeline

From repository root:

```powershell
venv\Scripts\python.exe main.py
```

This runs:

```text
feature pipeline
sequence pipeline
split pipeline
visualization pipeline
model training
model evaluation
final visualization refresh
```

---

## Run API

```powershell
venv\Scripts\python.exe -m src.api
```

API docs:

```text
http://127.0.0.1:8000/docs
```

Main endpoints:

```text
GET  /health
GET  /models
GET  /models/{model_name}
POST /predict
POST /predict/batch
POST /predict/sequence-index
POST /predict/from-candles
```

Example:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/predict/sequence-index `
  -ContentType "application/json" `
  -Body '{"model_name":"bidirectional_multibranch_lstm","index":102196}'
```

Live raw-candle prediction:

```text
POST /predict/from-candles
```

This endpoint accepts raw OHLCV candles, rebuilds the same 19-feature contract
used in training, extracts the latest causal windows, applies the saved scaler,
and runs the selected model.

For the default multi-timeframe model, send:

```text
candles_5m
candles_15m
candles_1h
```

Each candle requires:

```text
timestamp, open, high, low, close, volume
```

Supply enough history for rolling features plus sequence windows:

```text
5m  : at least 48 + 64 candles
15m : at least 48 + 32 candles
1h  : at least 48 + 16 candles
```

---

## Run Web App

Start the API first, then:

```powershell
venv\Scripts\streamlit.exe run src\webapp\app.py
```

Open:

```text
http://localhost:8501
```

The web app is a REST client. It does not load PyTorch models directly.

Dashboard tabs:

- Inference
- Model Performance
- Contract
- Reports

Inference modes:

- stored sequence index
- precomputed feature-window JSON
- raw-candle JSON through `/predict/from-candles`

---

## Docker Runtime

Build and run API plus Streamlit:

```powershell
docker compose up --build api webapp
```

Services:

```text
api    -> http://127.0.0.1:8000
webapp -> http://127.0.0.1:8501
```

The compose stack mounts local runtime artifacts:

```text
artifacts/
data/sequences/
data/splits/
reports/
logs/
```

Shell helpers:

```bash
scripts/run_api.sh
scripts/run_webapp.sh
scripts/run_product_stack.sh
scripts/run_full_pipeline.sh
```

---

## API Prediction Response

The API returns raw and transformed values:

```json
{
  "prediction": 0.5795,
  "prediction_transformed": {
    "raw_log_relative": 0.5795,
    "volatility_ratio": 1.7854,
    "volatility_change_pct": 78.54
  },
  "actual_target": 0.6948,
  "actual_target_transformed": {
    "raw_log_relative": 0.6948,
    "volatility_ratio": 2.0033,
    "volatility_change_pct": 100.33
  }
}
```

Best practice:

- use raw log-relative output for training, loss, residual diagnostics
- use ratio and percent change for product/UI/trading interpretation
- do not treat percent change as price direction; it is volatility expansion or contraction

---

## Testing

```powershell
venv\Scripts\python.exe -m pytest -q
```

Compile smoke check:

```powershell
venv\Scripts\python.exe -m py_compile src\api\app.py src\webapp\app.py
```

---

## Production Notes

This repo is inference-service ready for local deployment. The next production hardening steps are:

- Dockerfile and pinned lockfile
- authentication/rate limiting for API
- live market-data adapter
- online feature builder for latest candles
- model version registry
- monitoring for prediction drift and residual drift
- scheduled re-evaluation and retraining
