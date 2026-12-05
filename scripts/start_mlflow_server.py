import os
import subprocess
from urllib.parse import quote


def backend_store_uri() -> str:
    username = quote(os.environ["POSTGRES_USER"], safe="")
    password = quote(os.environ["POSTGRES_PASSWORD"], safe="")
    database = quote(os.environ["POSTGRES_DB"], safe="")
    return f"postgresql+psycopg://{username}:{password}@postgres:5432/{database}"


def main() -> None:
    subprocess.run(
        [
            "mlflow",
            "server",
            "--host",
            "0.0.0.0",
            "--port",
            "5000",
            "--allowed-hosts",
            "mlflow:5000,localhost:5000,127.0.0.1:5000",
            "--backend-store-uri",
            backend_store_uri(),
            "--artifacts-destination",
            "s3://gridpulse-silver/mlflow-artifacts",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
