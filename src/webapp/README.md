# XAU Volatility Forecasting Web App

Run the API first:

```powershell
venv\Scripts\python.exe -m src.api
```

Then run the Streamlit app:

```powershell
venv\Scripts\streamlit.exe run src\webapp\app.py
```

Open:

```text
http://localhost:8501
```

If you launch Streamlit from outside the repository root, set `PYTHONPATH` first:

```powershell
$env:PYTHONPATH = "D:\Soorin\AI_Trading_Platform\XAU_Volatility_Forecasting"
venv\Scripts\streamlit.exe run src\webapp\app.py
```

The app calls the REST API for all predictions. It does not import or execute the
model directly.

If the API is protected with `XAU_API_KEY`, enter the same key in the sidebar.

## Input Modes

- `Stored sequence index`: uses local historical sequence artifacts through the API.
- `Feature-window JSON`: sends precomputed `x_5m`, `x_15m`, and `x_1h` arrays.
- `Live Candles`: loads valid example payloads from `/predict/from-candles/example`
  and sends OHLCV candles to `/predict/from-candles`; the API builds live features
  and windows.

## Production Panels

- `Models & Ops`: API deep health, latency summaries, warmup, reload, and model metrics.
- `Contract`: target, feature columns, sequence windows, model version, and model hash.
- `Reports`: local pipeline visualization plots and CSV tables.

## Docker

From the repository root:

```powershell
docker compose up --build api webapp
```
