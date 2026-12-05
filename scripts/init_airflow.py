import json
import os
import subprocess
import sys

import psycopg2
from psycopg2 import sql


def run_airflow(*arguments: str, capture_output: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["airflow", *arguments],
        check=True,
        capture_output=capture_output,
        text=True,
    )


def ensure_airflow_database() -> None:
    connection = psycopg2.connect(
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ.get("POSTGRES_HOST", "postgres"),
        port=os.environ.get("POSTGRES_PORT", "5432"),
    )
    try:
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT 1 FROM pg_database WHERE datname = %s",
                ("airflow",),
            )
            if cursor.fetchone() is None:
                cursor.execute(
                    sql.SQL("CREATE DATABASE {}").format(sql.Identifier("airflow"))
                )
    finally:
        connection.close()


def main() -> None:
    username = os.environ.get("AIRFLOW_ADMIN_USERNAME", "admin")
    password = os.environ.get("AIRFLOW_ADMIN_PASSWORD")
    if not password:
        raise ValueError("AIRFLOW_ADMIN_PASSWORD doit être défini.")

    ensure_airflow_database()
    run_airflow("db", "migrate")
    result = run_airflow("users", "list", "--output", "json", capture_output=True)
    users = json.loads(result.stdout)
    if any(user.get("username") == username for user in users):
        print(f"Utilisateur Airflow {username!r} déjà créé.")
        return

    run_airflow(
        "users",
        "create",
        "--username",
        username,
        "--firstname",
        "GridPulse",
        "--lastname",
        "Admin",
        "--role",
        "Admin",
        "--email",
        "admin@gridpulse.local",
        "--password",
        password,
    )
    print(f"Utilisateur administrateur Airflow {username!r} créé.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError):
        print("Échec de l'initialisation Airflow.", file=sys.stderr)
        raise
