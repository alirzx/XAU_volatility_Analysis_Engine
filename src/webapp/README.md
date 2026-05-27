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

## Input Modes

- `Stored sequence index`: uses local historical sequence artifacts through the API.
- `Feature-window JSON`: sends precomputed `x_5m`, `x_15m`, and `x_1h` arrays.
- `Raw-candle JSON`: sends OHLCV candles to `/predict/from-candles`; the API builds live features and windows.

## Docker

From the repository root:

```powershell
docker compose up --build api webapp
```
