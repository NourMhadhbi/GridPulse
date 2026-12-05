import argparse
import json
import uuid
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DAILY_PATH = ROOT / "data" / "silver" / "daily.parquet"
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
    if not DAILY_PATH.is_file():
        raise FileNotFoundError(f"Jeu journalier introuvable : {DAILY_PATH}")

    daily = pd.read_parquet(
        DAILY_PATH,
        columns=["LCLid", "day", "n", "somme", "utilisable"],
    )
    daily["day"] = pd.to_datetime(daily["day"], errors="coerce").dt.normalize()
    selected = daily.loc[
        daily["day"].between(start, end)
        & daily["LCLid"].notna()
        & daily["somme"].notna()
    ].copy()
    if selected.empty:
        raise ValueError(
            f"Aucun relevé journalier pour la période {start.date()}–{end.date()}."
        )

    households = sorted(selected["LCLid"].astype(str).unique())
    household_sample = set(households[: args.max_households])
    selected = selected.loc[selected["LCLid"].astype(str).isin(household_sample)]
    selected = selected.sort_values(["day", "LCLid"])
    replay_id = str(uuid.uuid4())
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for row in selected.itertuples(index=False):
            event = {
                "replay_id": replay_id,
                "household_id": str(row.LCLid),
                "day": row.day.date().isoformat(),
                "consumption_kwh": float(row.somme),
                "reading_count": int(row.n) if pd.notna(row.n) else None,
                "usable": (
                    bool(row.utilisable) if pd.notna(row.utilisable) else None
                ),
            }
            output.write(json.dumps(event, allow_nan=False) + "\n")

    print(f"Événements préparés : {len(selected)}.")
    print(f"Période : {start.date()} à {end.date()} (jeu historique).")
    print(f"Foyers sélectionnés : {selected['LCLid'].nunique()}.")
    print(f"Identifiant de rejeu : {replay_id}.")
    print(f"Fichier : {args.output}")
    print("Ces événements alimenteront une simulation Kafka, pas une source live.")


if __name__ == "__main__":
    main()
