import logging
import math
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, AsyncIterator, Awaitable, Callable

import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from mlflow.tracking import MlflowClient
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from psycopg import Error as PsycopgError
from psycopg import connect
from starlette.requests import Request
from starlette.responses import Response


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
HTTP_REQUESTS = Counter(
    "gridpulse_http_requests_total",
    "Nombre de requêtes HTTP reçues par l'API.",
    ("method", "handler", "status"),
)
HTTP_REQUEST_DURATION = Histogram(
    "gridpulse_http_request_duration_seconds",
    "Durée des requêtes HTTP de l'API en secondes.",
    ("method", "handler"),
)
FORECAST_EVALUATION_UP = Gauge(
    "gridpulse_forecast_evaluation_up",
    "Indique si les métriques de qualité du modèle ont pu être calculées.",
)
FORECAST_EVALUATION_COUNT = Gauge(
    "gridpulse_forecast_evaluated_predictions",
    "Nombre de prévisions évaluées avec une consommation réelle.",
    ("model", "version"),
)
FORECAST_MAE = Gauge(
    "gridpulse_forecast_mae_kwh",
    "Erreur absolue moyenne des prévisions évaluées, en kWh.",
    ("model", "version"),
)
FORECAST_RMSE = Gauge(
    "gridpulse_forecast_rmse_kwh",
    "Racine de l'erreur quadratique moyenne des prévisions évaluées, en kWh.",
    ("model", "version"),
)
FORECAST_WAPE = Gauge(
    "gridpulse_forecast_wape_percent",
    "Erreur absolue pondérée des prévisions évaluées, en pourcentage.",
    ("model", "version"),
)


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


@app.middleware("http")
async def record_http_metrics(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    started_at = time.perf_counter()
    handler = "unmatched"
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        route = request.scope.get("route")
        if route is not None:
            handler = route.path
        return response
    finally:
        HTTP_REQUESTS.labels(
            method=request.method,
            handler=handler,
            status=str(status_code),
        ).inc()
        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            handler=handler,
        ).observe(time.perf_counter() - started_at)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    household_id: str = Field(min_length=1)
    forecast_date: date
    features: dict[str, Annotated[float, Field(allow_inf_nan=False)]]


class ActualConsumptionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    household_id: str = Field(min_length=1)
    forecast_date: date
    actual_kwh: Annotated[float, Field(ge=0, allow_inf_nan=False)]


class UpdatedModelVersion(BaseModel):
    model: str
    version: str


class ActualConsumptionResponse(BaseModel):
    household_id: str
    forecast_date: date
    actual_kwh: float
    updated_predictions: int
    model_versions: list[UpdatedModelVersion]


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


def forecast_evaluation() -> dict[str, float | int | None | str]:
    try:
        with connect(**database_settings()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT
                        count(*),
                        avg(abs(actual_kwh - predicted_kwh)),
                        sqrt(avg(power(actual_kwh - predicted_kwh, 2))),
                        100 * sum(abs(actual_kwh - predicted_kwh))
                            / NULLIF(sum(abs(actual_kwh)), 0)
                    FROM forecast_predictions
                    WHERE model_name = %s
                      AND model_version = %s
                      AND actual_kwh IS NOT NULL
                    """,
                    (MODEL_NAME, str(_model_version.version)),
                )
                count, mae, rmse, wape = cursor.fetchone()
    except PsycopgError:
        logger.exception("Impossible de calculer les métriques de qualité du modèle.")
        raise HTTPException(
            status_code=503,
            detail="Les métriques du modèle sont indisponibles.",
        ) from None

    return {
        "model": MODEL_NAME,
        "version": str(_model_version.version),
        "evaluated_predictions": count,
        "mae_kwh": mae,
        "rmse_kwh": rmse,
        "wape_percent": wape,
    }


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    try:
        evaluation = forecast_evaluation()
    except HTTPException:
        FORECAST_EVALUATION_UP.set(0)
        logger.exception("Les métriques métier ne sont pas incluses dans ce scrape.")
    else:
        FORECAST_EVALUATION_UP.set(1)
        labels = (MODEL_NAME, str(_model_version.version))
        FORECAST_EVALUATION_COUNT.labels(*labels).set(
            evaluation["evaluated_predictions"]
        )
        if evaluation["mae_kwh"] is None:
            FORECAST_MAE.remove(*labels)
            FORECAST_RMSE.remove(*labels)
            FORECAST_WAPE.remove(*labels)
        else:
            FORECAST_MAE.labels(*labels).set(evaluation["mae_kwh"])
            FORECAST_RMSE.labels(*labels).set(evaluation["rmse_kwh"])
            if evaluation["wape_percent"] is None:
                FORECAST_WAPE.remove(*labels)
            else:
                FORECAST_WAPE.labels(*labels).set(evaluation["wape_percent"])
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-metrics")
def model_metrics() -> dict[str, float | int | None | str]:
    return forecast_evaluation()


@app.put("/actuals")
def record_actual_consumption(
    request: ActualConsumptionRequest,
) -> ActualConsumptionResponse:
    try:
        with connect(**database_settings()) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE forecast_predictions
                    SET actual_kwh = %s,
                        updated_at = now()
                    WHERE household_id = %s
                      AND forecast_date = %s
                      AND actual_kwh IS NULL
                    RETURNING model_name, model_version
                    """,
                    (
                        request.actual_kwh,
                        request.household_id,
                        request.forecast_date,
                    ),
                )
                updated_models = cursor.fetchall()
    except PsycopgError:
        logger.exception("Impossible d'enregistrer une consommation réelle.")
        raise HTTPException(
            status_code=503,
            detail="La consommation réelle n'a pas pu être enregistrée.",
        ) from None

    if not updated_models:
        raise HTTPException(
            status_code=404,
            detail=(
                "Aucune prévision en attente trouvée pour ce foyer et cette date."
            ),
        )

    return ActualConsumptionResponse(
        household_id=request.household_id,
        forecast_date=request.forecast_date,
        actual_kwh=request.actual_kwh,
        updated_predictions=len(updated_models),
        model_versions=[
            UpdatedModelVersion(model=model_name, version=version)
            for model_name, version in updated_models
        ],
    )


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
