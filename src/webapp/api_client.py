from typing import Any, Dict, Optional

import requests


class VolatilityAPIClient:
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def deep_health(self) -> Dict[str, Any]:
        return self._get("/health/deep")

    def endpoint_help(self) -> Dict[str, Any]:
        return self._get("/help/endpoints")

    def registry(self) -> Dict[str, Any]:
        return self._get("/registry")

    def registry_champion(self) -> Dict[str, Any]:
        return self._get("/registry/champion")

    def list_models(self):
        return self._get("/models")

    def model_metadata(self, model_name: str):
        return self._get(f"/models/{model_name}")

    def warmup_model(self, model_name: str):
        return self._post(f"/models/{model_name}/warmup", {})

    def reload_model(self, model_name: str):
        return self._post(f"/models/{model_name}/reload", {})

    def provider_status(
        self,
        source: Optional[str] = None,
        symbol: str = "XAUUSD",
        timeframe: str = "5m",
    ):
        return self._get(
            "/market/provider/status",
            params={
                "source": source,
                "symbol": symbol,
                "timeframe": timeframe,
            },
        )

    def forecast_stream_url(
        self,
        symbol: str,
        model_name: Optional[str] = None,
        source: Optional[str] = None,
        refresh_buffer: bool = True,
        interval_seconds: float = 60.0,
        iterations: int = 0,
    ):
        params = {
            "symbol": symbol,
            "model_name": model_name or "champion",
            "refresh_buffer": str(refresh_buffer).lower(),
            "interval_seconds": interval_seconds,
            "iterations": iterations,
        }
        if source:
            params["source"] = source
        prepared = requests.Request(
            "GET",
            f"{self.base_url}/forecast/stream",
            params=params,
        ).prepare()
        return prepared.url

    def buffer_status(
        self,
        symbol: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        params = {}
        if symbol:
            params["symbol"] = symbol
        if model_name:
            params["model_name"] = model_name
        return self._get("/market/buffer/status", params=params or None)

    def refresh_buffer(
        self,
        symbol: str,
        model_name: Optional[str] = None,
        source: Optional[str] = None,
    ):
        return self._post(
            "/market/buffer/refresh",
            {
                "symbol": symbol,
                "model_name": model_name or "champion",
                "source": source,
            },
        )

    def latest_buffer(
        self,
        symbol: str,
        model_name: Optional[str] = None,
    ):
        return self._get(
            "/market/buffer/latest",
            params={"symbol": symbol, "model_name": model_name or "champion"},
        )

    def live_forecast(
        self,
        symbol: str,
        model_name: Optional[str] = None,
        source: Optional[str] = None,
        refresh_buffer: bool = True,
    ):
        return self._post(
            "/forecast/live",
            {
                "symbol": symbol,
                "model_name": model_name or "champion",
                "source": source,
                "refresh_buffer": refresh_buffer,
            },
        )

    def monitoring_live(self, limit: int = 500):
        return self._get("/monitoring/live", params={"limit": limit})

    def monitoring_drift(self, limit: int = 500):
        return self._get("/monitoring/drift", params={"limit": limit})

    def monitoring_performance(self, limit: int = 500):
        return self._get("/monitoring/performance", params={"limit": limit})

    def label_status(self):
        return self._get("/monitoring/label-status")

    def run_label_job(self, limit: int = 100, source: Optional[str] = None):
        return self._post(
            "/admin/labels/run",
            {"limit": limit, "source": source},
        )

    def promote_model(self, model_name: str, reason: str):
        return self._post(
            "/admin/registry/promote",
            {"model_name": model_name, "reason": reason},
        )

    def rollback_registry(self, reason: str):
        return self._post("/admin/registry/rollback", {"reason": reason})

    def candle_example(self, model_name: Optional[str] = None):
        params = {"model_name": model_name} if model_name else None
        return self._get("/predict/from-candles/example", params=params)

    def predict_sequence_index(
        self,
        index: int,
        model_name: Optional[str] = None,
    ):
        payload = {
            "index": index,
            "model_name": model_name,
        }
        return self._post("/predict/sequence-index", payload)

    def predict(self, payload: Dict[str, Any]):
        return self._post("/predict", payload)

    def predict_from_candles(self, payload: Dict[str, Any]):
        return self._post("/predict/from-candles", payload)

    def _headers(self):
        headers = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None):
        response = requests.get(
            f"{self.base_url}{path}",
            params=params,
            headers=self._headers(),
            timeout=30,
        )
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: Dict[str, Any]):
        response = requests.post(
            f"{self.base_url}{path}",
            json=payload,
            headers=self._headers(),
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
