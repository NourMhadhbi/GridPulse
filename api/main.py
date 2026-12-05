import math
import os
from pathlib import Path
from typing import Annotated

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "gridpulse-forecast"
MODEL_ALIAS = "champion"
DEFAULT_TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
_client = MlflowClient()
_model_version = _client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
_feature_names = list(_model.feature_names_in_)

app = FastAPI(
    title="GridPulse Forecast API",
    description="Prévision de la consommation journalière J+1 des foyers.",
    version="0.1.0",
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: dict[str, Annotated[float, Field(allow_inf_nan=False)]]


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "alias": MODEL_ALIAS,
        "version": str(_model_version.version),
    }


@app.get("/schema")
def input_schema() -> dict[str, list[str]]:
    return {"required_features": _feature_names}


@app.post("/predict")
def predict(request: ForecastRequest) -> dict[str, float | str]:
    received = set(request.features)
    expected = set(_feature_names)
    missing = sorted(expected - received)
    unexpected = sorted(received - expected)
    if missing or unexpected:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing, "unexpected_features": unexpected},
        )

    if not all(math.isfinite(value) for value in request.features.values()):
        raise HTTPException(status_code=422, detail="Toutes les variables doivent être finies.")

    row = pd.DataFrame(
        [{name: request.features[name] for name in _feature_names}],
        columns=_feature_names,
    )
    prediction = float(_model.predict(row)[0])
    return {
        "prediction_kwh": prediction,
        "model": MODEL_NAME,
        "version": str(_model_version.version),
    }
