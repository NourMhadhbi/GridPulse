from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="gridpulse_historical_forecast_replay",
    description=(
        "Rejoue manuellement une prévision historique pour valider l'intégration "
        "sans enregistrer une observation de production."
    ),
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    tags=["gridpulse", "historical-replay", "demo"],
) as dag:
    replay_historical_forecast = BashOperator(
        task_id="replay_historical_forecast",
        bash_command=(
            "python /opt/airflow/scripts/run_historical_api_replay.py "
            "--api-url http://api:8000 "
            "--payload /opt/airflow/data/historical_predict_payload.json "
            "--metadata /opt/airflow/data/historical_predict_payload.meta.json"
        ),
    )
