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
