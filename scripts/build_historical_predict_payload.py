import argparse
import json
import math
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SILVER = ROOT / "data" / "silver"
TEST_PREDICTIONS = SILVER / "ml" / "ml_forecast_test.parquet"
METEO_FEATURES = (
    "temp_moy_utc",
    "temp_min_utc",
    "temp_max_utc",
    "humidity",
    "windSpeed",
    "cloudCover",
    "duree_jour_h",
)
LAG_DAYS = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)
HDD_BASE = 15.5


def get_api_features(api_url: str) -> list[str]:
    with urlopen(f"{api_url.rstrip('/')}/schema", timeout=10) as response:
        schema = json.load(response)
    features = schema.get("required_features")
    if not isinstance(features, list) or not all(
        isinstance(name, str) for name in features
    ):
        raise ValueError("Le schéma de l'API ne contient pas required_features valide.")
    return features


def read_sources():
    daily = pd.read_parquet(SILVER / "daily.parquet")
    daily["day"] = pd.to_datetime(daily["day"]).dt.normalize()
    daily = daily.loc[daily["utilisable"], ["LCLid", "day", "somme", "n"]]
    daily = daily.set_index("LCLid").sort_index()

    households = pd.read_parquet(SILVER / "foyers.parquet")
    household_by_id = households.drop_duplicates("LCLid").set_index("LCLid").to_dict(
        orient="index"
    )

    segments = pd.read_parquet(SILVER / "ml" / "segments.parquet")
    segment_by_id = segments.drop_duplicates("LCLid").set_index("LCLid")[
        "segment"
    ].to_dict()

    profile = pd.read_parquet(SILVER / "ml" / "features_foyers_2012.parquet")
    if "LCLid" not in profile.columns:
        profile = profile.reset_index()
    level_by_id = profile.drop_duplicates("LCLid").set_index("LCLid")[
        "log_niveau"
    ].to_dict()

    holidays = pd.read_parquet(SILVER / "feries.parquet")
    holiday_days = set(pd.to_datetime(holidays["date"]).dt.normalize())
    weather = pd.read_parquet(SILVER / "meteo_jour.parquet")
    weather["jour"] = pd.to_datetime(weather["jour"]).dt.normalize()
    tariffs = pd.read_parquet(SILVER / "tarifs.parquet")
    tariffs["jour"] = pd.to_datetime(tariffs["jour"]).dt.normalize()
    return (
        daily,
        weather,
        holiday_days,
        tariffs,
        household_by_id,
        segment_by_id,
        level_by_id,
    )


def build_features(
    household_id: str,
    target_day: pd.Timestamp,
    required_features: list[str],
    consumption: pd.Series,
    weather: pd.DataFrame,
    holiday_days: set,
    tariffs: pd.DataFrame,
    household_by_id: dict,
    segment_by_id: dict,
    level_by_id: dict,
) -> dict[str, float]:
    features: dict[str, float] = {}
    for lag in LAG_DAYS:
        value = consumption.get(target_day - pd.Timedelta(days=lag))
        if value is None or pd.isna(value):
            raise ValueError(
                f"Historique insuffisant pour {household_id} au "
                f"{target_day.date()} : consommation J-{lag} absente."
            )
        features[f"y_lag{lag}"] = float(value)

    features["moy_1_7"] = sum(features[f"y_lag{lag}"] for lag in range(1, 8)) / 7
    features["moy_jsem"] = sum(
        features[f"y_lag{lag}"] for lag in (7, 14, 21, 28)
    ) / 4

    day_of_week = target_day.dayofweek
    month = target_day.month
    features.update(
        {
            "dow": float(day_of_week),
            "mois": float(month),
            "we": float(day_of_week >= 5),
            "noel": float(
                (month == 12 and target_day.day >= 24)
                or (month == 1 and target_day.day <= 1)
            ),
            "jda_sin": math.sin(2 * math.pi * target_day.dayofyear / 365.25),
            "jda_cos": math.cos(2 * math.pi * target_day.dayofyear / 365.25),
        }
    )

    features.update(
        {
            "ferie": float(target_day in holiday_days),
            "veille_ferie": float(target_day + pd.Timedelta(days=1) in holiday_days),
            "lendemain_ferie": float(
                target_day - pd.Timedelta(days=1) in holiday_days
            ),
        }
    )

    weather_rows = weather.loc[weather["jour"] == target_day]
    if weather_rows.empty:
        raise ValueError(f"Météo historique absente pour le {target_day.date()}.")
    weather_row = weather_rows.iloc[0]
    for name in METEO_FEATURES:
        if name in required_features:
            if name not in weather.columns or pd.isna(weather_row[name]):
                raise ValueError(f"Variable météo {name} absente ou invalide.")
            features[name] = float(weather_row[name])
    if "hdd" in required_features:
        if "temp_moy_utc" not in weather.columns or pd.isna(
            weather_row["temp_moy_utc"]
        ):
            raise ValueError("temp_moy_utc est nécessaire au calcul de hdd.")
        features["hdd"] = max(HDD_BASE - float(weather_row["temp_moy_utc"]), 0.0)

    target_tariffs = tariffs.loc[tariffs["jour"] == target_day, "niveau"]
    features["n_high"] = float(target_tariffs.eq("High").sum())
    features["n_low"] = float(target_tariffs.eq("Low").sum())
    if tariffs.empty:
        raise ValueError("Le fichier tarifs.parquet est vide.")
    first_tariff_day = tariffs["jour"].min()
    last_tariff_day = tariffs["jour"].max()
    features["essai_dtou"] = float(
        first_tariff_day <= target_day <= last_tariff_day
    )

    if household_id not in household_by_id:
        raise ValueError(f"Foyer absent de foyers.parquet : {household_id}")
    household = household_by_id[household_id]
    segment = int(segment_by_id.get(household_id, -1))
    log_level = level_by_id.get(household_id)
    if log_level is None or pd.isna(log_level):
        raise ValueError(f"Profil 2012 absent pour le foyer : {household_id}")
    acorn_group = household["Acorn_grouped_propre"]
    if pd.isna(acorn_group):
        raise ValueError(f"Groupe ACORN absent pour le foyer : {household_id}")
    tou = float(household["stdorToU"] == "ToU")
    features.update(
        {
            "tou": tou,
            "tou_x_high": tou * features["n_high"],
            "tou_x_essai": tou * features["essai_dtou"],
            "log_niveau_2012": log_level,
        }
    )

    dummy_features = [
        name
        for name in required_features
        if name.startswith("acorn_") or name.startswith("seg_")
    ]
    for name in dummy_features:
        features[name] = 0.0
    acorn_feature = f"acorn_{acorn_group}"
    segment_feature = f"seg_{segment}"
    if acorn_feature in dummy_features:
        features[acorn_feature] = 1.0
    if segment_feature in dummy_features:
        features[segment_feature] = 1.0

    missing = sorted(set(required_features) - features.keys())
    if missing:
        raise ValueError(
            "Le script ne sait pas calculer ces variables du modèle : "
            + ", ".join(missing)
        )
    invalid = [
        name
        for name in required_features
        if pd.isna(features[name]) or not math.isfinite(features[name])
    ]
    if invalid:
        raise ValueError(
            "Valeurs manquantes ou non finies pour : " + ", ".join(invalid)
        )
    return {name: float(features[name]) for name in required_features}


def build_payload(
    api_url: str,
    household_id: str | None,
    forecast_date: str | None = None,
) -> tuple[dict, float]:
    if not TEST_PREDICTIONS.is_file():
        raise FileNotFoundError(f"Prédictions de test introuvables : {TEST_PREDICTIONS}")

    required_features = get_api_features(api_url)
    predictions = pd.read_parquet(TEST_PREDICTIONS)
    predictions["day"] = pd.to_datetime(predictions["day"]).dt.normalize()
    if household_id is not None:
        predictions = predictions.loc[predictions["LCLid"] == household_id]
    if forecast_date is not None:
        requested_day = pd.to_datetime(forecast_date, errors="raise").normalize()
        predictions = predictions.loc[predictions["day"] == requested_day]
    predictions = predictions.sort_values(["day", "LCLid"])
    if predictions.empty:
        filters = []
        if household_id is not None:
            filters.append(f"foyer={household_id}")
        if forecast_date is not None:
            filters.append(f"date={forecast_date}")
        details = ", ".join(filters) if filters else "aucun filtre"
        raise ValueError(
            "Aucune ligne de test ne correspond aux critères : " + details
        )

    (
        daily,
        weather,
        holiday_days,
        tariffs,
        household_by_id,
        segment_by_id,
        level_by_id,
    ) = read_sources()
    consumption_by_id: dict[str, pd.Series] = {}
    last_error: ValueError | None = None
    for row in predictions.itertuples(index=False):
        try:
            household_id = row.LCLid
            if household_id not in consumption_by_id:
                try:
                    household_daily = daily.loc[household_id]
                except KeyError:
                    raise ValueError(
                        f"Aucune consommation historique pour le foyer {household_id}."
                    ) from None
                consumption_by_id[household_id] = household_daily.drop_duplicates(
                    "day"
                ).set_index("day")["somme"]
            features = build_features(
                household_id=household_id,
                target_day=row.day,
                required_features=required_features,
                consumption=consumption_by_id[household_id],
                weather=weather,
                holiday_days=holiday_days,
                tariffs=tariffs,
                household_by_id=household_by_id,
                segment_by_id=segment_by_id,
                level_by_id=level_by_id,
            )
        except ValueError as error:
            last_error = error
            continue
        payload = {
            "household_id": row.LCLid,
            "forecast_date": row.day.date().isoformat(),
            "features": features,
        }
        return payload, float(row.reel_kwh)

    if last_error is not None:
        raise ValueError(
            "Impossible de préparer une ligne historique complète. "
            f"Dernière cause : {last_error}"
        ) from last_error
    raise ValueError("Aucune ligne de test exploitable n'a été trouvée.")


def build_reference_features(
    sample_size: int, required_features: list[str]
) -> tuple[list[dict[str, float]], int]:
    if not TEST_PREDICTIONS.is_file():
        raise FileNotFoundError(f"Prédictions de test introuvables : {TEST_PREDICTIONS}")
    if sample_size < 1:
        raise ValueError("La taille de l'échantillon doit être positive.")

    predictions = pd.read_parquet(TEST_PREDICTIONS)
    predictions["day"] = pd.to_datetime(predictions["day"]).dt.normalize()
    predictions = predictions.sample(
        n=min(sample_size, len(predictions)),
        random_state=42,
    )
    if predictions.empty:
        raise ValueError("Le jeu de test historique ne contient aucune prévision.")

    (
        daily,
        weather,
        holiday_days,
        tariffs,
        household_by_id,
        segment_by_id,
        level_by_id,
    ) = read_sources()
    consumption_by_id: dict[str, pd.Series] = {}
    feature_rows: list[dict[str, float]] = []
    skipped = 0
    for row in predictions.itertuples(index=False):
        try:
            household_id = row.LCLid
            if household_id not in consumption_by_id:
                try:
                    household_daily = daily.loc[household_id]
                except KeyError:
                    raise ValueError(
                        f"Aucune consommation historique pour le foyer {household_id}."
                    ) from None
                consumption_by_id[household_id] = household_daily.drop_duplicates(
                    "day"
                ).set_index("day")["somme"]
            feature_rows.append(
                build_features(
                    household_id=household_id,
                    target_day=row.day,
                    required_features=required_features,
                    consumption=consumption_by_id[household_id],
                    weather=weather,
                    holiday_days=holiday_days,
                    tariffs=tariffs,
                    household_by_id=household_by_id,
                    segment_by_id=segment_by_id,
                    level_by_id=level_by_id,
                )
            )
        except ValueError:
            skipped += 1

    if len(feature_rows) < 30:
        raise ValueError(
            "Moins de 30 lignes historiques complètes ont été préparées "
            f"({len(feature_rows)} valides, {skipped} ignorées)."
        )
    return feature_rows, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Construit un corps de requête /predict avec une ligne réelle "
            "du jeu de test historique."
        )
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--household-id")
    parser.add_argument(
        "--forecast-date",
        help="Date historique au format YYYY-MM-DD, présente dans le jeu de test.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "historical_predict_payload.json",
    )
    args = parser.parse_args()

    payload, actual_kwh = build_payload(
        args.api_url,
        args.household_id,
        args.forecast_date,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    metadata_path = args.output.with_name(f"{args.output.stem}.meta.json")
    metadata = {
        "household_id": payload["household_id"],
        "forecast_date": payload["forecast_date"],
        "actual_kwh": actual_kwh,
        "replay_type": "historical_demo",
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Payload API écrit dans : {args.output}")
    print(f"Métadonnées du rejeu écrites dans : {metadata_path}")
    print(f"Foyer : {payload['household_id']}")
    print(f"Date historique : {payload['forecast_date']}")
    print(f"Consommation réellement observée : {actual_kwh:.6f} kWh")
    print("Le script n'a pas envoyé de requête POST à l'API.")
    print(
        "Note : le rejeu utilise la météo observée du jour cible, "
        "comme le notebook d'entraînement."
    )


if __name__ == "__main__":
    main()
