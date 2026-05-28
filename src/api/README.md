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
GET  /health/deep
GET  /models
GET  /models/{model_name}
POST /models/{model_name}/warmup
POST /models/{model_name}/reload
POST /predict
POST /predict/batch
POST /predict/sequence-index
POST /predict/from-candles
GET  /predict/from-candles/example
POST /admin/models/{model_name}/warmup
POST /admin/models/{model_name}/reload
```

## Production Controls

The API includes request IDs, latency headers, optional API-key authentication,
in-memory rate limiting, model warmup/reload endpoints, and JSONL prediction
audit logging.

Optional environment variables:

```text
XAU_API_KEY                    # enables X-API-Key auth when set
XAU_RATE_LIMIT_PER_MINUTE      # default: 120
XAU_RATE_LIMIT_WINDOW_SECONDS  # default: 60
```

Prediction responses include:

```text
request_id
model_version
model_hash
prediction
prediction_transformed
```

Runtime logs:

```text
logs/api_requests.jsonl
logs/prediction_audit.jsonl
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

Swagger's default placeholder values are not valid market candles. Use
`GET /predict/from-candles/example?model_name=transformer` or
`GET /predict/from-candles/example?model_name=bidirectional_multibranch_lstm`
to generate a valid smoke-test payload.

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

Supply valid ISO timestamps and enough candle history for rolling features plus
the model window. For the default model this means at least:

```text
5m  : 48 rolling bars + 64 sequence rows = 112 raw candles
15m : 48 rolling bars + 32 sequence rows = 80 raw candles
1h  : 48 rolling bars + 16 sequence rows = 64 raw candles
```

## Docker

```powershell
docker compose up --build api webapp
```
