"""SurgiAlert API.

Run from the repository root:
    uvicorn backend.main:app --reload
Then open http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.schemas import PredictionRequest, PredictionResponse
from ml.config import MODELS_DIR
from ml.prediction import SurgPredict

LOGGER = logging.getLogger("surgialert.api")
FRONTEND_ORIGINS = ["http://localhost:4200", "http://127.0.0.1:4200"]  # Angular dev server


def get_service(request: Request) -> SurgPredict:
    service = request.app.state.service
    if service is None:
        raise HTTPException(503, "Prediction models are not loaded. See the server log.")
    return service


def create_app(model_dir: Path | None = None) -> FastAPI:
    folder = Path(model_dir or os.getenv("SURGIALERT_MODEL_DIR", MODELS_DIR / "ta60"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.service = SurgPredict(folder)
        except Exception:  # start anyway so that /health can report the problem
            LOGGER.exception("Could not load models from %s", folder)
            app.state.service = None
        yield

    app = FastAPI(title="SurgiAlert API", version="0.5.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=FRONTEND_ORIGINS,
        allow_methods=["GET", "POST"], allow_headers=["*"],
    )

    @app.get("/health")
    def health(request: Request) -> dict:
        ready = request.app.state.service is not None
        return {"status": "ok" if ready else "models_not_loaded", "models_loaded": ready}

    @app.get("/api/v1/model-info")
    def model_info(service: SurgPredict = Depends(get_service)) -> dict:
        return service.info()

    @app.post("/api/v1/predict", response_model=PredictionResponse)
    def predict(body: PredictionRequest, service: SurgPredict = Depends(get_service)) -> dict:
        try:
            result = service.predict(
                body.patient.model_dump(), [lab.model_dump() for lab in body.labs],
                body.checkpoint_h, body.explain,
            )
        except Exception:  # never log patient data or send internals to the client
            LOGGER.exception("Prediction failed at checkpoint %s", body.checkpoint_h)
            raise HTTPException(500, "Prediction failed. See the server log.") from None
        return {"patient_reference": body.patient_reference, **result}

    return app


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = create_app()