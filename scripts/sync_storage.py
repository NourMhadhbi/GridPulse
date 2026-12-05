import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pyarrow.parquet as pq
import s3fs
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient
from psycopg import connect


ROOT = Path(__file__).resolve().parents[1]
SILVER_DIR = ROOT / "data" / "silver"
PREDICTIONS_PATH = SILVER_DIR / "ml" / "ml_forecast_test.parquet"
METRICS_PATH = ROOT / "models" / "forecast_champion_metrics.json"
MODEL_NAME = "gridpulse-forecast"
MODEL_ALIAS = "champion"

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS artifact_catalog (
    source_path TEXT PRIMARY KEY,
    bucket TEXT NOT NULL,
    object_key TEXT NOT NULL UNIQUE,
    size_bytes BIGINT NOT NULL CHECK (size_bytes >= 0),
    sha256 CHAR(64) NOT NULL,
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS forecast_predictions (
    household_id TEXT NOT NULL,
    forecast_date DATE NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    actual_kwh DOUBLE PRECISION,
    predicted_kwh DOUBLE PRECISION NOT NULL,
    segment INTEGER,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (household_id, forecast_date, model_name, model_version),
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
);

CREATE TABLE IF NOT EXISTS forecast_feature_observations (
    household_id TEXT NOT NULL,
    forecast_date DATE NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    features JSONB NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (household_id, forecast_date, model_name, model_version)
);

CREATE TABLE IF NOT EXISTS forecast_drift_reference (
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    reference_data JSONB NOT NULL,
    sample_size INTEGER NOT NULL CHECK (sample_size > 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (model_name, model_version)
);
"""

CREATE_STAGE_SQL = """
CREATE TEMP TABLE forecast_predictions_stage (
    household_id TEXT NOT NULL,
    forecast_date DATE NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    actual_kwh DOUBLE PRECISION NOT NULL,
    predicted_kwh DOUBLE PRECISION NOT NULL,
    segment INTEGER
) ON COMMIT DROP;
"""

UPSERT_PREDICTIONS_SQL = """
INSERT INTO forecast_predictions (
    household_id, forecast_date, model_name, model_version,
    actual_kwh, predicted_kwh, segment
)
SELECT
    household_id, forecast_date, model_name, model_version,
    actual_kwh, predicted_kwh, segment
FROM forecast_predictions_stage
ON CONFLICT (household_id, forecast_date, model_name, model_version)
DO UPDATE SET
    actual_kwh = EXCLUDED.actual_kwh,
    predicted_kwh = EXCLUDED.predicted_kwh,
    segment = EXCLUDED.segment,
    updated_at = now();
"""


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"La variable {name} doit être définie dans le fichier .env.")
    return value


def parquet_artifacts() -> list[Path]:
    if not SILVER_DIR.is_dir():
        raise FileNotFoundError(f"Couche silver introuvable : {SILVER_DIR}")
    return sorted(
        path
        for path in SILVER_DIR.rglob("*.parquet")
        if not any(part.startswith("_") for part in path.relative_to(SILVER_DIR).parts)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_rows(model_version: str) -> Any:
    if not PREDICTIONS_PATH.is_file():
        raise FileNotFoundError(f"Prédictions de test introuvables : {PREDICTIONS_PATH}")
    required_columns = {"LCLid", "day", "reel_kwh", "prevu_kwh", "segment"}
    schema_columns = set(pq.read_schema(PREDICTIONS_PATH).names)
    if not required_columns <= schema_columns:
        raise ValueError(
            "Colonnes manquantes dans les prédictions : "
            + ", ".join(sorted(required_columns - schema_columns))
        )

    parquet = pq.ParquetFile(PREDICTIONS_PATH)
    for batch in parquet.iter_batches(
        batch_size=10_000,
        columns=["LCLid", "day", "reel_kwh", "prevu_kwh", "segment"],
    ):
        for row in batch.to_pylist():
            actual = float(row["reel_kwh"])
            predicted = float(row["prevu_kwh"])
            if not math.isfinite(actual) or not math.isfinite(predicted):
                raise ValueError("Une prédiction contient une valeur non finie.")
            forecast_date = row["day"]
            if hasattr(forecast_date, "date"):
                forecast_date = forecast_date.date()
            segment = row["segment"]
            yield (
                row["LCLid"],
                forecast_date,
                MODEL_NAME,
                model_version,
                actual,
                predicted,
                None if segment is None else int(segment),
            )


def sync_artifacts(connection: Any, filesystem: s3fs.S3FileSystem, bucket: str) -> int:
    artifacts = parquet_artifacts()
    uploaded = 0
    with connection.cursor() as cursor:
        cursor.execute("SELECT source_path, size_bytes, sha256 FROM artifact_catalog")
        existing = {row[0]: (row[1], row[2].strip()) for row in cursor.fetchall()}

    for path in artifacts:
        relative = path.relative_to(SILVER_DIR).as_posix()
        key = relative
        size = path.stat().st_size
        digest = sha256_file(path)
        if (
            existing.get(relative) == (size, digest)
            and filesystem.exists(f"{bucket}/{key}")
        ):
            continue

        filesystem.put_file(str(path), f"{bucket}/{key}")
        with connection.transaction():
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO artifact_catalog (
                        source_path, bucket, object_key, size_bytes, sha256
                    ) VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (source_path) DO UPDATE SET
                        bucket = EXCLUDED.bucket,
                        object_key = EXCLUDED.object_key,
                        size_bytes = EXCLUDED.size_bytes,
                        sha256 = EXCLUDED.sha256,
                        uploaded_at = now()
                    """,
                    (relative, bucket, key, size, digest),
                )
        uploaded += 1
        print(f"Parquet envoyé : {relative} ({size:,} octets)")

    print(f"Parquets inchangés ignorés : {len(artifacts) - uploaded}")
    return uploaded


def sync_predictions(connection: Any, model_version: str) -> int:
    total = 0
    batch: list[tuple[Any, ...]] = []
    copy_sql = """
        COPY forecast_predictions_stage (
            household_id, forecast_date, model_name, model_version,
            actual_kwh, predicted_kwh, segment
        ) FROM STDIN
    """
    with connection.transaction():
        with connection.cursor() as cursor:
            cursor.execute(CREATE_STAGE_SQL)
            for prediction in prediction_rows(model_version):
                batch.append(prediction)
                if len(batch) == 10_000:
                    with cursor.copy(copy_sql) as copy:
                        for row in batch:
                            copy.write_row(row)
                    cursor.execute(UPSERT_PREDICTIONS_SQL)
                    cursor.execute("TRUNCATE forecast_predictions_stage")
                    total += len(batch)
                    batch.clear()
            if batch:
                with cursor.copy(copy_sql) as copy:
                    for row in batch:
                        copy.write_row(row)
            cursor.execute(UPSERT_PREDICTIONS_SQL)
            total += len(batch)
    return total


def main() -> None:
    load_dotenv(ROOT / ".env")
    bucket = os.environ.get("SEAWEEDFS_BUCKET", "gridpulse-silver")
    endpoint = os.environ.get("S3_ENDPOINT_URL", "http://127.0.0.1:8333")
    filesystem = s3fs.S3FileSystem(
        key=required_env("SEAWEEDFS_ACCESS_KEY"),
        secret=required_env("SEAWEEDFS_SECRET_KEY"),
        client_kwargs={"endpoint_url": endpoint},
        config_kwargs={"s3": {"addressing_style": "path"}},
    )
    if bucket not in filesystem.ls(""):
        raise ValueError(f"Bucket SeaweedFS absent : {bucket}")

    mlflow.set_tracking_uri(
        os.environ.get(
            "MLFLOW_TRACKING_URI",
            "sqlite:///" + (ROOT / "mlflow.db").as_posix(),
        )
    )
    version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    if metrics.get("champion") is None:
        raise ValueError(f"Métriques du champion invalides : {METRICS_PATH}")

    database = {
        "host": os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        "port": int(os.environ.get("POSTGRES_PORT", "5433")),
        "dbname": required_env("POSTGRES_DB"),
        "user": required_env("POSTGRES_USER"),
        "password": required_env("POSTGRES_PASSWORD"),
    }
    with connect(**database) as connection:
        with connection.cursor() as cursor:
            cursor.execute(CREATE_TABLES_SQL)
        artifact_count = sync_artifacts(connection, filesystem, bucket)
        prediction_count = sync_predictions(connection, str(version))
        with connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM artifact_catalog")
            catalog_count = cursor.fetchone()[0]
            cursor.execute("SELECT count(*) FROM forecast_predictions")
            stored_prediction_count = cursor.fetchone()[0]

    print(
        f"Terminé : {artifact_count} fichiers Parquet envoyés, "
        f"{catalog_count} artefacts catalogués, {prediction_count} prédictions "
        f"chargées ; {stored_prediction_count} lignes de prévision présentes."
    )


if __name__ == "__main__":
    main()
