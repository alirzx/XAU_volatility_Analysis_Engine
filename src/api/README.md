# XAU Volatility Forecasting API

Production REST API for model-bundle inference.

## Run

From the repository root:

```powershell
venv\Scripts\python.exe -m src.api
```

Open:

```text
http://127.0.0.1:8000/docs
```

Alternative explicit Uvicorn command:

```powershell
venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```

If you run from outside the repository root, set `PYTHONPATH` first:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\python.exe -m src.api
```

## Endpoints

```text
GET  /health
GET  /models
GET  /models/{model_name}
POST /predict
POST /predict/batch
POST /predict/sequence-index
POST /predict/from-candles
```

## Default Model

The configured default production model is:

```text
bidirectional_multibranch_lstm
```

Expected bundle:

```text
artifacts/model_bundles/bidirectional_multibranch_lstm/
  metadata.json
  model.pt
  model_config.yaml
  scaler.joblib
  feature_columns.json
  target_spec.json
```

## Example

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://127.0.0.1:8000/predict/sequence-index `
  -ContentType "application/json" `
  -Body '{"model_name":"bidirectional_multibranch_lstm","index":0}'
```

## Live Candle Prediction

`POST /predict/from-candles` accepts raw OHLCV candles and builds the same
feature contract used during training.

Multi-timeframe models require:

```json
{
  "model_name": "bidirectional_multibranch_lstm",
  "candles_5m": [
    {"timestamp": "2026-01-01T00:00:00Z", "open": 2000, "high": 2001, "low": 1999, "close": 2000.5, "volume": 100}
  ],
  "candles_15m": [],
  "candles_1h": []
}
```

Supply enough candle history for rolling features plus the model window. For the
default model this means more than:

```text
5m  : 48 rolling bars + 64 sequence rows
15m : 48 rolling bars + 32 sequence rows
1h  : 48 rolling bars + 16 sequence rows
```

## Docker

```powershell
docker compose up --build api webapp
```
