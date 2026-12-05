import os
import unittest
from unittest.mock import patch

from sqlalchemy.engine import make_url

from scripts.start_mlflow_server import backend_store_uri


class MlflowServerTests(unittest.TestCase):
    def test_backend_store_uri_encodes_credentials(self) -> None:
        with patch.dict(
            os.environ,
            {
                "POSTGRES_USER": "grid user",
                "POSTGRES_PASSWORD": "p@ss:/word",
                "POSTGRES_DB": "grid pulse",
            },
        ):
            uri = backend_store_uri()

        parsed_uri = make_url(uri)
        self.assertEqual(parsed_uri.drivername, "postgresql+psycopg")
        self.assertEqual(parsed_uri.username, "grid user")
        self.assertEqual(parsed_uri.password, "p@ss:/word")
        self.assertEqual(parsed_uri.host, "postgres")
        self.assertEqual(parsed_uri.port, 5432)
        self.assertEqual(parsed_uri.database, "grid pulse")


if __name__ == "__main__":
    unittest.main()
