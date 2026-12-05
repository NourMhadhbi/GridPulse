import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
MODEL_PATH = ROOT / "models" / "forecast_champion.joblib"
METRICS_PATH = ROOT / "models" / "forecast_champion_metrics.json"
TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI",
    "sqlite:///" + (ROOT / "mlflow.db").as_posix(),
)
EXPERIMENT_NAME = "gridpulse"
REGISTERED_MODEL_NAME = "gridpulse-forecast"
TRUSTED_SKOPS_TYPES = [
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
]


def main() -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Modèle champion introuvable : {MODEL_PATH}")
    if not METRICS_PATH.is_file():
        raise FileNotFoundError(f"Métriques du champion introuvables : {METRICS_PATH}")

    payload = joblib.load(MODEL_PATH)
    if not isinstance(payload, dict) or not {"modele", "variables", "nom"} <= payload.keys():
        raise ValueError(f"Format de modèle champion inattendu : {MODEL_PATH}")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    test_metrics = metrics.get("test")
    if not isinstance(test_metrics, dict) or not test_metrics:
        raise ValueError(f"Métriques de test absentes ou invalides : {METRICS_PATH}")

    mlflow.set_tracking_uri(TRACKING_URI)
    experiment = mlflow.set_experiment(EXPERIMENT_NAME)
    client = MlflowClient()

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="prevision_champion_test_final_import",
    ) as run:
        mlflow.set_tags(
            {
                "tache": "prevision",
                "stage": "test_final",
                "source": "modele_deja_entraine",
            }
        )
        mlflow.log_params(
            {
                "modele": payload["nom"],
                "n_features": len(payload["variables"]),
                "periode_test": "2014-01-01/2014-02-28",
            }
        )
        mlflow.log_metrics(
            {
                f"test_{key.replace('%', 'pct')}": float(value)
                for key, value in test_metrics.items()
            }
        )
        mlflow.sklearn.log_model(
            sk_model=payload["modele"],
            name="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            skops_trusted_types=TRUSTED_SKOPS_TYPES,
        )

        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        version = next((item for item in versions if item.run_id == run.info.run_id), None)
        if version is None:
            raise RuntimeError("Le modèle a été journalisé, mais sa version MLflow est introuvable.")
        client.set_registered_model_alias(
            REGISTERED_MODEL_NAME,
            "champion",
            version.version,
        )

    print(f"MLflow URI : {TRACKING_URI}")
    print(f"Run ID : {run.info.run_id}")
    print(f"Modèle enregistré : models:/{REGISTERED_MODEL_NAME}@champion")


if __name__ == "__main__":
    main()
