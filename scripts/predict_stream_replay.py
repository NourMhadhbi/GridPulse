import argparse
import json
import math
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compact_stream_replay import deduplicate_events


KEY_COLUMNS = ["replay_id", "household_id", "day"]


def event_keys(events: pd.DataFrame) -> set[tuple[str, str, str]]:
    normalized = events[KEY_COLUMNS].copy()
    normalized["day"] = pd.to_datetime(normalized["day"], errors="raise").dt.strftime(
        "%Y-%m-%d"
    )
    return {
        (str(replay_id), str(household_id), str(day))
        for replay_id, household_id, day in normalized.itertuples(
            index=False, name=None
        )
    }


def wait_for_stream_events(
    expected_events: pd.DataFrame,
    stream_output: Path,
    timeout_seconds: int,
    poll_interval_seconds: int,
) -> pd.DataFrame:
    if "features_json" not in expected_events.columns:
        raise ValueError(
            "Les événements ne contiennent pas features_json. "
            "Relance scripts\\prepare_stream_replay.py."
        )
    conflicting_features = (
        expected_events.groupby(KEY_COLUMNS, dropna=False)["features_json"]
        .nunique(dropna=False)
        .gt(1)
    )
    if conflicting_features.any():
        raise ValueError(
            "Un événement possède plusieurs jeux de variables pour la même clé."
        )
    expected = deduplicate_events(expected_events)
    if not expected["usable"].map(lambda value: value is True or value == 1).all():
        raise ValueError("Le rejeu contient des événements non utilisables.")
    if expected["replay_id"].nunique() != 1:
        raise ValueError("Le fichier d'entrée doit contenir un seul replay_id.")
    if expected["features_json"].isna().any():
        raise ValueError("Une ou plusieurs variables préparées sont absentes.")

    expected_keys = event_keys(expected)
    deadline = time.monotonic() + timeout_seconds
    while True:
        files = sorted(stream_output.rglob("part-*.parquet"))
        if files:
            written = pd.concat(
                (pd.read_parquet(file) for file in files),
                ignore_index=True,
            )
            replay_id = expected["replay_id"].iloc[0]
            written = written.loc[written["replay_id"] == replay_id]
            if not written.empty:
                if "features_json" not in written.columns:
                    raise ValueError(
                        "La sortie Spark ne contient pas features_json. "
                        "Reconstruis et redémarre le service spark-streaming."
                    )
                written = deduplicate_events(written)
                available_keys = event_keys(written)
                if expected_keys <= available_keys:
                    expected_features = {
                        (
                            str(event.replay_id),
                            str(event.household_id),
                            pd.Timestamp(event.day).strftime("%Y-%m-%d"),
                        ): event.features_json
                        for event in expected.itertuples(index=False)
                    }
                    for event in written.itertuples(index=False):
                        key = (
                            str(event.replay_id),
                            str(event.household_id),
                            pd.Timestamp(event.day).strftime("%Y-%m-%d"),
                        )
                        if event.features_json != expected_features[key]:
                            raise ValueError(
                                f"Les variables enregistrées par Spark ne "
                                f"correspondent pas au rejeu pour {key}."
                            )
                    return written
                print(
                    "En attente de Spark : "
                    f"{len(expected_keys & available_keys)}/{len(expected_keys)} "
                    "événements uniques disponibles.",
                    flush=True,
                )

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Spark n'a pas écrit les {len(expected_keys)} événements attendus "
                f"dans {stream_output} en {timeout_seconds} secondes."
            )
        time.sleep(min(poll_interval_seconds, remaining))


def request_prediction(
    api_url: str,
    household_id: str,
    forecast_date: str,
    features: dict[str, float],
    required_features: list[str],
) -> dict:
    missing = sorted(set(required_features) - set(features))
    unexpected = sorted(set(features) - set(required_features))
    if missing or unexpected:
        raise ValueError(
            f"Variables incorrectes pour {household_id} le {forecast_date} : "
            f"manquantes={missing}, inattendues={unexpected}."
        )
    if any(not math.isfinite(float(value)) for value in features.values()):
        raise ValueError(
            f"Variables non finies pour {household_id} le {forecast_date}."
        )
    request = Request(
        f"{api_url.rstrip('/')}/predict?persist=false",
        data=json.dumps(
            {
                "household_id": household_id,
                "forecast_date": forecast_date,
                "features": features,
            },
            allow_nan=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            prediction = json.load(response)
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"L'API a refusé la prévision de {household_id} pour "
            f"{forecast_date} (HTTP {error.code}) : {details}"
        ) from error

    required = {"prediction_kwh", "model", "version"}
    missing = required.difference(prediction)
    if missing:
        raise ValueError(
            f"Réponse API incomplète pour {household_id} : "
            f"{', '.join(sorted(missing))}."
        )
    predicted_kwh = float(prediction["prediction_kwh"])
    if not math.isfinite(predicted_kwh):
        raise ValueError(
            f"L'API a retourné une prévision non finie pour {household_id} "
            f"le {forecast_date}."
        )
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Attend les événements validés par Spark puis appelle l'API avec "
            "les variables préparées, sans persister les résultats en base."
        )
    )
    parser.add_argument("--api-url", default="http://api:8000")
    parser.add_argument(
        "--events",
        type=Path,
        default=ROOT / "data" / "stream_replay_events.jsonl",
    )
    parser.add_argument(
        "--stream-output",
        type=Path,
        default=ROOT / "data" / "processed" / "realtime_stream_recovery",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "data" / "processed" / "realtime_stream_predictions",
    )
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--poll-interval-seconds", type=int, default=10)
    args = parser.parse_args()
    if args.timeout_seconds < 1:
        raise ValueError("--timeout-seconds doit être supérieur à zéro.")
    if args.poll_interval_seconds < 1:
        raise ValueError("--poll-interval-seconds doit être supérieur à zéro.")
    if not args.events.is_file():
        raise FileNotFoundError(f"Fichier d'événements introuvable : {args.events}")

    expected_events = pd.read_json(args.events, lines=True)
    if expected_events.empty:
        raise ValueError(f"Aucun événement dans {args.events}.")
    expected_events = deduplicate_events(expected_events)
    written_events = wait_for_stream_events(
        expected_events,
        args.stream_output,
        args.timeout_seconds,
        args.poll_interval_seconds,
    )
    replay_id = str(written_events["replay_id"].iloc[0])

    with urlopen(f"{args.api_url.rstrip('/')}/schema", timeout=10) as response:
        schema = json.load(response)
    required_features = schema.get("required_features")
    if not isinstance(required_features, list) or not all(
        isinstance(name, str) for name in required_features
    ):
        raise ValueError("Le schéma de l'API ne contient pas required_features valide.")

    features_by_key = {}
    for event in expected_events.itertuples(index=False):
        key = (
            str(event.replay_id),
            str(event.household_id),
            pd.Timestamp(event.day).strftime("%Y-%m-%d"),
        )
        try:
            features = json.loads(event.features_json)
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(f"features_json invalide pour la clé {key}.") from error
        if not isinstance(features, dict):
            raise ValueError(f"features_json doit être un objet pour la clé {key}.")
        features_by_key[key] = {name: float(value) for name, value in features.items()}

    prediction_rows: list[dict] = []

    for event in written_events.sort_values(["day", "household_id"]).itertuples(
        index=False
    ):
        household_id = str(event.household_id)
        target_day = pd.Timestamp(event.day).normalize()
        key = (
            str(event.replay_id),
            household_id,
            target_day.strftime("%Y-%m-%d"),
        )
        if key not in features_by_key:
            raise ValueError(
                f"Variables absentes pour l'événement accepté par Spark : {key}."
            )
        features = features_by_key[key]
        prediction = request_prediction(
            api_url=args.api_url,
            household_id=household_id,
            forecast_date=target_day.date().isoformat(),
            features=features,
            required_features=required_features,
        )
        actual_kwh = float(event.consumption_kwh)
        predicted_kwh = float(prediction["prediction_kwh"])
        prediction_rows.append(
            {
                "replay_id": replay_id,
                "household_id": household_id,
                "day": target_day,
                "consumption_kwh": actual_kwh,
                "prediction_kwh": predicted_kwh,
                "absolute_error_kwh": abs(predicted_kwh - actual_kwh),
                "model": prediction["model"],
                "model_version": str(prediction["version"]),
            }
        )
        print(
            f"Prévision {len(prediction_rows)}/{len(written_events)} : "
            f"{household_id}, {target_day.date()}, "
            f"{predicted_kwh:.3f} kWh (réel : {actual_kwh:.3f} kWh).",
            flush=True,
        )

    results = pd.DataFrame(prediction_rows)
    if len(results) != len(expected_events.drop_duplicates(KEY_COLUMNS)):
        raise ValueError(
            "Le nombre de prévisions ne correspond pas au nombre d'événements attendus."
        )
    actual_total = float(results["consumption_kwh"].abs().sum())
    mae = float(results["absolute_error_kwh"].mean())
    rmse = math.sqrt(
        float(
            (
                (results["prediction_kwh"] - results["consumption_kwh"]) ** 2
            ).mean()
        )
    )
    wape = (
        100.0 * float(results["absolute_error_kwh"].sum()) / actual_total
        if actual_total
        else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{replay_id}.parquet"
    results.to_parquet(output, index=False)
    print(f"Prévisions calculées : {len(results)}.")
    print(f"MAE : {mae:.3f} kWh ; RMSE : {rmse:.3f} kWh ; WAPE : {wape}.")
    print(f"Résultats : {output}")
    print("Les appels API utilisent persist=false ; PostgreSQL n'a pas été modifié.")
    print(
        "Évaluation de démonstration historique : la météo observée à la date "
        "cible est utilisée."
    )


if __name__ == "__main__":
    main()
