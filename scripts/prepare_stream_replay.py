import argparse
import json
import sys
import uuid
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_historical_predict_payload import (
    build_features,
    get_api_features,
    read_sources,
)

DEFAULT_OUTPUT = ROOT / "data" / "stream_replay_events.jsonl"
BATCH_CUTOFF = pd.Timestamp("2014-01-01")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Prépare des événements JSONL pour simuler un flux Kafka depuis "
            "une période historique distincte du batch."
        )
    )
    parser.add_argument("--start-date", default="2014-01-01")
    parser.add_argument("--end-date", default="2014-01-07")
    parser.add_argument("--max-households", type=int, default=20)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    start = pd.Timestamp(args.start_date).normalize()
    end = pd.Timestamp(args.end_date).normalize()
    if start < BATCH_CUTOFF:
        raise ValueError(
            "La période streaming doit commencer le 2014-01-01 ou après, "
            "pour rester séparée du batch historique."
        )
    if end < start:
        raise ValueError("--end-date doit être le même jour ou après --start-date.")
    if args.max_households < 1:
        raise ValueError("--max-households doit être supérieur à zéro.")
    required_features = get_api_features(args.api_url)
    (
        daily,
        weather,
        holiday_days,
        tariffs,
        household_by_id,
        segment_by_id,
        level_by_id,
    ) = read_sources()
    daily = daily.reset_index()
    daily["day"] = pd.to_datetime(daily["day"], errors="coerce").dt.normalize()
    selected = daily.loc[
        daily["day"].between(start, end) & daily["LCLid"].notna()
    ].copy()
    if selected.empty:
        raise ValueError(
            f"Aucun relevé journalier pour la période {start.date()}–{end.date()}."
        )

    households = sorted(selected["LCLid"].astype(str).unique())
    consumption_by_id: dict[str, pd.Series] = {}
    prepared_events: list[dict] = []
    selected_households: list[str] = []
    skipped_households = 0
    expected_days = set(pd.date_range(start, end, freq="D"))

    for household_id in households:
        if len(selected_households) >= args.max_households:
            break
        household_rows = selected.loc[selected["LCLid"].astype(str) == household_id]
        if set(household_rows["day"]) != expected_days:
            skipped_households += 1
            continue
        if household_id not in consumption_by_id:
            household_daily = daily.loc[daily["LCLid"] == household_id]
            consumption_by_id[household_id] = (
                household_daily.drop_duplicates("day").set_index("day")["somme"]
            )
        household_events: list[dict] = []
        try:
            for row in household_rows.itertuples(index=False):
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
                household_events.append(
                    {
                        "household_id": household_id,
                        "day": row.day.date().isoformat(),
                        "consumption_kwh": float(row.somme),
                        "reading_count": int(row.n),
                        "usable": True,
                        "features_json": json.dumps(
                            features, allow_nan=False, sort_keys=True
                        ),
                    }
                )
        except ValueError as error:
            skipped_households += 1
            print(f"Foyer ignoré {household_id} : {error}")
            continue

        selected_households.append(household_id)
        prepared_events.extend(household_events)

    if not prepared_events:
        raise ValueError(
            "Aucun foyer ne dispose de toutes les journées et variables "
            "nécessaires pour le modèle."
        )

    replay_id = str(uuid.uuid4())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for event in prepared_events:
            event["replay_id"] = replay_id
            output.write(json.dumps(event, allow_nan=False) + "\n")

    print(f"Événements préparés : {len(prepared_events)}.")
    print(f"Période : {start.date()} à {end.date()} (jeu historique).")
    print(f"Foyers sélectionnés : {len(selected_households)}.")
    print(f"Foyers ignorés faute de données complètes : {skipped_households}.")
    print(f"Identifiant de rejeu : {replay_id}.")
    print(f"Variables du modèle calculées : {len(required_features)}.")
    print(f"Fichier : {args.output}")
    print("Ces événements alimenteront une simulation Kafka, pas une source live.")


if __name__ == "__main__":
    main()
