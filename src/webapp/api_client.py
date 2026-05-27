from typing import Any, Dict, Optional

import requests


class VolatilityAPIClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def health(self) -> Dict[str, Any]:
        return self._get("/health")

    def list_models(self):
        return self._get("/models")

    def model_metadata(self, model_name: str):
        return self._get(f"/models/{model_name}")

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

    def _get(self, path: str):
        response = requests.get(f"{self.base_url}{path}", timeout=30)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, payload: Dict[str, Any]):
        response = requests.post(f"{self.base_url}{path}", json=payload, timeout=60)
        response.raise_for_status()
        return response.json()
