import argparse
import json
import time
from pathlib import Path

from kafka import KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import TopicAlreadyExistsError


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publie dans Kafka les événements du rejeu préparé en JSONL."
    )
    parser.add_argument("--input", type=Path, default=Path("/opt/airflow/data/stream_replay_events.jsonl"))
    parser.add_argument("--bootstrap-servers", default="kafka:9092")
    parser.add_argument("--topic", default="gridpulse.daily.readings")
    parser.add_argument("--interval-seconds", type=float, default=0.1)
    args = parser.parse_args()
    if args.interval_seconds < 0:
        raise ValueError("--interval-seconds ne peut pas être négatif.")
    if not args.input.is_file():
        raise FileNotFoundError(f"Fichier d'événements introuvable : {args.input}")

    admin = KafkaAdminClient(
        bootstrap_servers=args.bootstrap_servers,
        client_id="gridpulse-replay-admin",
    )
    try:
        try:
            admin.create_topics(
                [NewTopic(name=args.topic, num_partitions=1, replication_factor=1)],
                validate_only=False,
            )
        except TopicAlreadyExistsError:
            pass
    finally:
        admin.close()

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap_servers,
        key_serializer=lambda value: value.encode("utf-8"),
        value_serializer=lambda value: json.dumps(value, allow_nan=False).encode("utf-8"),
        acks="all",
        retries=5,
    )
    published = 0
    try:
        with args.input.open("r", encoding="utf-8") as events:
            for line_number, line in enumerate(events, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                    key = event["household_id"]
                except (json.JSONDecodeError, KeyError, TypeError) as error:
                    raise ValueError(
                        f"Événement JSONL invalide à la ligne {line_number}."
                    ) from error
                producer.send(args.topic, key=key, value=event).get(timeout=30)
                published += 1
                if args.interval_seconds:
                    time.sleep(args.interval_seconds)
    finally:
        producer.flush(timeout=30)
        producer.close(timeout=30)

    if published == 0:
        raise ValueError(f"Aucun événement publié depuis {args.input}.")
    print(f"Événements publiés : {published}.")
    print(f"Topic Kafka : {args.topic}.")
    print("Rejeu historique simulé : ces événements ne sont pas des données live.")


if __name__ == "__main__":
    main()
