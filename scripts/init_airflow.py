import json
import os
import subprocess
import sys


def run_airflow(*arguments: str, capture_output: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["airflow", *arguments],
        check=True,
        capture_output=capture_output,
        text=True,
    )


def main() -> None:
    username = os.environ.get("AIRFLOW_ADMIN_USERNAME", "admin")
    password = os.environ.get("AIRFLOW_ADMIN_PASSWORD")
    if not password:
        raise ValueError("AIRFLOW_ADMIN_PASSWORD doit être défini.")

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
