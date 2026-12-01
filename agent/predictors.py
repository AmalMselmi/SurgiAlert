"""Two ways to reach the same prediction service."""
from __future__ import annotations

from pathlib import Path

import httpx

from ml.config import MODELS_DIR
from ml.prediction import SurgPredict


class LocalPredictor:
    """Runs the Phase 5 service inside this program."""

    def __init__(self, model_dir: Path | None = None):
        self.service = SurgPredict(model_dir or MODELS_DIR / "ta60")

    def turnaround_min(self) -> float:
        return self.service.info()["lab_turnaround_min"]

    def predict(self, data: dict, explain: bool = True) -> dict:
        return self.service.predict(
            data["patient"], data["labs"], data["checkpoint_h"], explain)


class ApiPredictor:
    """Calls the running FastAPI server."""

    def __init__(self, base_url: str, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=base_url, timeout=60, trust_env=False)

    def turnaround_min(self) -> float:
        response = self.client.get("/api/v1/model-info")
        response.raise_for_status()
        return response.json()["lab_turnaround_min"]

    def predict(self, data: dict, explain: bool = True) -> dict:
        response = self.client.post("/api/v1/predict", json={**data, "explain": explain})
        response.raise_for_status()
        return response.json()