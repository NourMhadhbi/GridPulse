import logging
import math
import os
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, AsyncIterator

import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from mlflow.tracking import MlflowClient
from psycopg import Error as PsycopgError
from psycopg import connect


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "gridpulse-forecast"
MODEL_ALIAS = "champion"
DEFAULT_TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
logger = logging.getLogger(__name__)

load_dotenv(ROOT / ".env")
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
_client = MlflowClient()
_model_version = _client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
_feature_names = list(_model.feature_names_in_)


def database_settings() -> dict[str, str | int]:
    required = ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"Configuration PostgreSQL manquante : {', '.join(missing)}.",
        )
    return {
        "host": os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        "port": int(os.environ.get("POSTGRES_PORT", "5433")),
        "dbname": os.environ["POSTGRES_DB"],
        "user": os.environ["POSTGRES_USER"],
        "password": os.environ["POSTGRES_PASSWORD"],
    }


def initialize_database() -> None:
    with connect(**database_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS forecast_predictions (
                    household_id TEXT NOT NULL,
                    forecast_date DATE NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    actual_kwh DOUBLE PRECISION,
                    predicted_kwh DOUBLE PRECISION NOT NULL,
                    segment INTEGER,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    PRIMARY KEY (
                        household_id, forecast_date, model_name, model_version
                    ),
                    CHECK (
                        actual_kwh IS NULL OR (
                            actual_kwh > '-Infinity'::DOUBLE PRECISION
                            AND actual_kwh < 'Infinity'::DOUBLE PRECISION
                        )
                    ),
                    CHECK (
                        predicted_kwh > '-Infinity'::DOUBLE PRECISION
                        AND predicted_kwh < 'Infinity'::DOUBLE PRECISION
                    )
                )
                """
            )
            cursor.execute(
                "ALTER TABLE forecast_predictions "
                "ALTER COLUMN actual_kwh DROP NOT NULL"
            )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        initialize_database()
    except PsycopgError:
        logger.exception("Impossible d'initialiser le stockage PostgreSQL.")
        raise
    yield


app = FastAPI(
    title="GridPulse Forecast API",
    description="Prévision de la consommation journalière J+1 des foyers.",
    version="0.1.0",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    household_id: str = Field(min_length=1)
    forecast_date: date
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
    try:
        with connect(**database_settings()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO forecast_predictions (
                        household_id, forecast_date, model_name, model_version,
                        actual_kwh, predicted_kwh, segment
                    ) VALUES (%s, %s, %s, %s, NULL, %s, NULL)
                    ON CONFLICT (
                        household_id, forecast_date, model_name, model_version
                    )
                    DO UPDATE SET
                        predicted_kwh = EXCLUDED.predicted_kwh,
                        updated_at = now()
                    """,
                    (
                        request.household_id,
                        request.forecast_date,
                        MODEL_NAME,
                        str(_model_version.version),
                        prediction,
                    ),
                )
    except PsycopgError:
        logger.exception("Échec de l'enregistrement d'une prévision dans PostgreSQL.")
        raise HTTPException(
            status_code=503,
            detail="La prévision a été calculée mais n'a pas pu être enregistrée.",
        ) from None

    return {
        "prediction_kwh": prediction,
        "model": MODEL_NAME,
        "version": str(_model_version.version),
        "household_id": request.household_id,
        "forecast_date": request.forecast_date.isoformat(),
    }
