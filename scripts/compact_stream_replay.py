import argparse
from pathlib import Path

import pandas as pd


KEY_COLUMNS = ["replay_id", "household_id", "day"]
PAYLOAD_COLUMNS = ["consumption_kwh", "reading_count", "usable"]
REQUIRED_COLUMNS = KEY_COLUMNS + PAYLOAD_COLUMNS


def deduplicate_events(events: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED_COLUMNS).difference(events.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le flux : {sorted(missing)}")
    if events[KEY_COLUMNS].isna().any().any():
        raise ValueError("Le flux contient une clé de rejeu incomplète.")

    conflicts = (
        events.groupby(KEY_COLUMNS, dropna=False)[PAYLOAD_COLUMNS]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    if conflicts.any():
        raise ValueError(
            f"{int(conflicts.sum())} clés de rejeu ont des valeurs contradictoires."
        )

    return (
        events.sort_values(KEY_COLUMNS)
        .drop_duplicates(subset=KEY_COLUMNS, keep="first")
        .reset_index(drop=True)
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Compacte les sorties Spark en gardant un événement par clé de rejeu."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "data" / "processed" / "realtime_stream_recovery",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "processed" / "realtime_stream_curated.parquet",
    )
    args = parser.parse_args()

    files = sorted(args.input.rglob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"Aucun fichier Parquet trouvé sous {args.input}.")
    if args.output.exists():
        raise FileExistsError(
            f"La sortie existe déjà : {args.output}. "
            "Choisis un autre chemin pour éviter d'écraser un résultat."
        )

    events = pd.concat((pd.read_parquet(file) for file in files), ignore_index=True)
    compacted = deduplicate_events(events)
    if compacted.empty:
        raise ValueError("Aucun événement ne reste après compactage.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    compacted.to_parquet(args.output, index=False)
    print(f"Fichiers Parquet lus : {len(files)}.")
    print(f"Lignes reçues : {len(events)}.")
    print(f"Événements uniques : {len(compacted)}.")
    print(f"Doublons retirés : {len(events) - len(compacted)}.")
    print(f"Rejeux : {compacted['replay_id'].nunique()}.")
    print(f"Sortie : {args.output}")


if __name__ == "__main__":
    main()
