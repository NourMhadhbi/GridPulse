import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Envoie un payload historique préparé à l'API "
            "sans persister la prévision."
        )
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--payload",
        type=Path,
        default=Path("/opt/airflow/data/historical_predict_payload.json"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("/opt/airflow/data/historical_predict_payload.meta.json"),
    )
    args = parser.parse_args()

    if not args.payload.is_file():
        raise FileNotFoundError(
            f"Payload absent : {args.payload}. "
            "Génère-le sur l'hôte avant de déclencher le DAG."
        )
    if not args.metadata.is_file():
        raise FileNotFoundError(
            f"Métadonnées absentes : {args.metadata}. "
            "Relance scripts\\build_historical_predict_payload.py sur l'hôte."
        )

    payload = json.loads(args.payload.read_text(encoding="utf-8"))
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("features"), dict):
        raise ValueError(f"Payload API invalide : {args.payload}")
    if (
        metadata.get("household_id") != payload.get("household_id")
        or metadata.get("forecast_date") != payload.get("forecast_date")
        or metadata.get("replay_type") != "historical_demo"
    ):
        raise ValueError(
            "Les métadonnées ne correspondent pas au payload historique."
        )
    actual_kwh = float(metadata["actual_kwh"])

    request = Request(
        f"{args.api_url.rstrip('/')}/predict?persist=false",
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        prediction = json.load(response)

    predicted_kwh = float(prediction["prediction_kwh"])
    absolute_error = abs(predicted_kwh - actual_kwh)
    print(f"Foyer : {payload['household_id']}")
    print(f"Date historique : {payload['forecast_date']}")
    print(f"Version modèle : {prediction['version']}")
    print(f"Consommation réellement observée : {actual_kwh:.6f} kWh")
    print(f"Prévision API : {predicted_kwh:.6f} kWh")
    print(f"Erreur absolue : {absolute_error:.6f} kWh")
    print("Prévision non persistée (persist=false).")
    print(
        "Note : ce rejeu utilise la météo observée à la date cible et "
        "n'est pas une prévision opérationnelle."
    )


if __name__ == "__main__":
    main()
