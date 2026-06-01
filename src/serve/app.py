"""
FastAPI inference service.

Startup:
    uvicorn src.serve.app:app --host 0.0.0.0 --port 8000

Environment variables:
    DAGSHUB_USERNAME   — DagsHub username
    DAGSHUB_REPO_NAME  — DagsHub repo name
    DAGSHUB_USER_TOKEN — DagsHub token
    LOG_FILE           — path for prediction log (default: logs/predictions.jsonl)
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.lightgbm
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient

from schemas import HealthResponse, PredictRequest, PredictResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = "demand-forecast"
LOG_FILE = Path(os.getenv("LOG_FILE", "logs/predictions.jsonl"))

_state: dict = {}


def setup_mlflow() -> None:
    dagshub_user = os.environ.get("DAGSHUB_USERNAME", "")
    dagshub_repo = os.environ.get("DAGSHUB_REPO_NAME", "")
    dagshub_token = os.environ.get("DAGSHUB_USER_TOKEN", "")

    if dagshub_user and dagshub_repo:
        tracking_uri = f"https://dagshub.com/{dagshub_user}/{dagshub_repo}.mlflow"
        mlflow.set_tracking_uri(tracking_uri)
        os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    else:
        mlflow.set_tracking_uri("mlruns")


def load_production_model():
    client = MlflowClient()
    versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
    if not versions:
        raise RuntimeError(f"No Production model found for '{MODEL_NAME}'")
    version = versions[0]
    model = mlflow.lightgbm.load_model(f"models:/{MODEL_NAME}/Production")
    return model, version


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_mlflow()
    try:
        model, version = load_production_model()
        _state["model"] = model
        _state["version"] = version.version
        _state["run_id"] = version.run_id
        logger.info(f"Loaded Production model version={version.version} run_id={version.run_id}")
    except Exception as e:
        logger.warning(f"Could not load Production model at startup: {e}")
        _state["model"] = None
        _state["version"] = None
        _state["run_id"] = None

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    yield

    _state.clear()


app = FastAPI(
    title="Demand Forecast API",
    description="Electricity demand forecasting — served from MLflow Production registry",
    version="1.0.0",
    lifespan=lifespan,
)


def build_feature_vector(req: PredictRequest) -> np.ndarray:
    """Build the feature vector in the order expected by the trained model."""
    import math

    def sin_cos(val, period):
        return math.sin(2 * math.pi * val / period), math.cos(2 * math.pi * val / period)

    hour_sin, hour_cos = sin_cos(req.hour, 24)
    dow_sin, dow_cos = sin_cos(req.day_of_week, 7)
    month_sin, month_cos = sin_cos(req.month, 12)

    features = [
        req.temperature_2m,
        req.relative_humidity_2m,
        req.wind_speed_10m,
        req.precipitation,
        req.surface_pressure,
        req.cloud_cover,
        req.is_day,
        hour_sin,
        hour_cos,
        dow_sin,
        dow_cos,
        month_sin,
        month_cos,
        req.temperature_2m_lag1 if req.temperature_2m_lag1 is not None else req.temperature_2m,
        req.temperature_2m_lag24 if req.temperature_2m_lag24 is not None else req.temperature_2m,
        req.demand_mw_lag1 if req.demand_mw_lag1 is not None else 3000.0,
        req.demand_mw_lag24 if req.demand_mw_lag24 is not None else 3000.0,
        req.temp_roll6 if req.temp_roll6 is not None else req.temperature_2m,
        req.demand_roll24 if req.demand_roll24 is not None else 3000.0,
    ]
    return np.array(features).reshape(1, -1)


def log_prediction(request: dict, prediction: float, model_version: str) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "input": request,
        "prediction": prediction,
    }
    try:
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        logger.warning(f"Failed to write prediction log: {e}")


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=_state.get("model") is not None,
        model_version=_state.get("version"),
        model_name=MODEL_NAME,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Check /health.")

    try:
        X = build_feature_vector(req)
        prediction = float(model.predict(X)[0])
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    log_prediction(req.model_dump(), prediction, _state["version"])

    return PredictResponse(
        demand_mw=round(prediction, 2),
        model_version=_state["version"],
        model_name=MODEL_NAME,
        run_id=_state["run_id"],
    )


@app.post("/reload-model")
async def reload_model():
    """Hot-reload the Production model from the registry without restarting."""
    try:
        model, version = load_production_model()
        _state["model"] = model
        _state["version"] = version.version
        _state["run_id"] = version.run_id
        return {"status": "reloaded", "version": version.version}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
