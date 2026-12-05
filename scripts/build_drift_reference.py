import argparse
import json
import os
import sys
from pathlib import Path
from urllib.request import urlopen

from dotenv import load_dotenv
from psycopg import connect
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.drift_monitoring import build_feature_reference
from build_historical_predict_payload import (
    build_reference_features,
    get_api_features,
)


def get_model_version(api_url: str) -> str:
    with urlopen(f"{api_url.rstrip('/')}/health", timeout=10) as response:
        health = json.load(response)
    version = health.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("La réponse /health ne contient pas de version valide.")
    return version


def database_settings() -> dict[str, str | int]:
    required = ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError(
            "Configuration PostgreSQL manquante : " + ", ".join(missing)
        )
    return {
        "host": os.environ.get("POSTGRES_HOST", "127.0.0.1"),
        "port": int(os.environ.get("POSTGRES_PORT", "5433")),
        "dbname": os.environ["POSTGRES_DB"],
        "user": os.environ["POSTGRES_USER"],
        "password": os.environ["POSTGRES_PASSWORD"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Construit et enregistre la référence historique de dérive."
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--sample-size", type=int, default=1000)
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    version = get_model_version(args.api_url)
    feature_names = get_api_features(args.api_url)
    rows, skipped = build_reference_features(args.sample_size, feature_names)
    if get_model_version(args.api_url) != version:
        raise ValueError(
            "La version du modèle servi a changé pendant la création de la référence."
        )
    reference = {
        name: build_feature_reference([row[name] for row in rows])
        for name in feature_names
    }

    with connect(**database_settings()) as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO forecast_drift_reference (
                    model_name, model_version, reference_data, sample_size
                ) VALUES (%s, %s, %s, %s)
                ON CONFLICT (model_name, model_version)
                DO UPDATE SET
                    reference_data = EXCLUDED.reference_data,
                    sample_size = EXCLUDED.sample_size,
                    created_at = now()
                """,
                ("gridpulse-forecast", version, Jsonb(reference), len(rows)),
            )

    print(f"Référence de dérive enregistrée pour la version {version}.")
    print(f"Échantillon de référence : {len(rows)} lignes.")
    print(f"Lignes historiques incomplètes ignorées : {skipped}.")
    print(f"Variables suivies : {len(feature_names)}.")


if __name__ == "__main__":
    main()
