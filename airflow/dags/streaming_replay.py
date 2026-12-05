from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="gridpulse_streaming_replay",
    description=(
        "Publie dans Kafka un petit rejeu historique préparé localement pour "
        "le traitement Spark Structured Streaming."
    ),
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["gridpulse", "kafka", "spark-streaming", "simulation"],
) as dag:
    publish_daily_events = BashOperator(
        task_id="publish_daily_events",
        bash_command=(
            "python /opt/airflow/scripts/publish_stream_replay.py "
            "--input /opt/airflow/data/stream_replay_events.jsonl "
            "--bootstrap-servers kafka:9092 "
            "--topic gridpulse.daily.readings "
            "--interval-seconds 0.1"
        ),
        retries=0,
    )
