import importlib
import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError
from psycopg import Error as PsycopgError

with (
    patch("mlflow.tracking.MlflowClient") as mlflow_client,
    patch("mlflow.sklearn.load_model") as load_model,
):
    mock_model = MagicMock()
    mock_model.feature_names_in_ = ["feature_a", "feature_b"]
    load_model.return_value = mock_model
    mlflow_client.return_value.get_model_version_by_alias.return_value = (
        SimpleNamespace(version="test-version")
    )
    main = importlib.import_module("api.main")


class ForecastApiTests(unittest.TestCase):
    def setUp(self) -> None:
        database_settings = patch(
            "api.main.database_settings",
            return_value={"dbname": "test_database"},
        )
        database_settings.start()
        self.addCleanup(database_settings.stop)

        self.connection = MagicMock()
        self.cursor = MagicMock()
        self.connection.__enter__.return_value = self.connection
        self.connection.cursor.return_value.__enter__.return_value = self.cursor

    def forecast_request(self) -> main.ForecastRequest:
        return main.ForecastRequest(
            household_id="household-test",
            forecast_date=date(2026, 12, 6),
            features={name: 0.0 for name in main._feature_names},
        )

    def test_health_and_schema_describe_served_model(self) -> None:
        self.assertEqual(
            main.health(),
            {
                "status": "ok",
                "model": main.MODEL_NAME,
                "alias": main.MODEL_ALIAS,
                "version": str(main._model_version.version),
            },
        )
        self.assertEqual(main.input_schema(), {"required_features": main._feature_names})

    @patch("api.main.connect")
    @patch("api.main._model.predict", return_value=[12.5])
    def test_predict_saves_prediction_with_model_version(
        self, predict_model: MagicMock, connect: MagicMock
    ) -> None:
        connect.return_value = self.connection

        result = main.predict(self.forecast_request())

        self.assertEqual(result["prediction_kwh"], 12.5)
        self.assertEqual(result["household_id"], "household-test")
        self.assertEqual(result["forecast_date"], "2026-12-06")
        self.assertEqual(result["version"], str(main._model_version.version))
        predict_model.assert_called_once()
        sql, params = self.cursor.execute.call_args.args
        self.assertIn("INSERT INTO forecast_predictions", sql)
        self.assertIn("ON CONFLICT", sql)
        self.assertEqual(params[0], "household-test")
        self.assertEqual(params[3], str(main._model_version.version))
        self.assertEqual(params[4], 12.5)

    @patch("api.main.connect")
    @patch("api.main._model.predict")
    def test_predict_rejects_missing_features_before_inference(
        self, predict_model: MagicMock, connect: MagicMock
    ) -> None:
        request = self.forecast_request()
        request.features.pop(main._feature_names[0])

        with self.assertRaises(HTTPException) as raised:
            main.predict(request)

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(
            raised.exception.detail["missing_features"], [main._feature_names[0]]
        )
        predict_model.assert_not_called()
        connect.assert_not_called()

    @patch("api.main.connect")
    @patch("api.main._model.predict")
    def test_predict_rejects_unexpected_features_before_inference(
        self, predict_model: MagicMock, connect: MagicMock
    ) -> None:
        request = self.forecast_request()
        request.features["unexpected"] = 1.0

        with self.assertRaises(HTTPException) as raised:
            main.predict(request)

        self.assertEqual(raised.exception.status_code, 422)
        self.assertEqual(raised.exception.detail["unexpected_features"], ["unexpected"])
        predict_model.assert_not_called()
        connect.assert_not_called()

    def test_requests_reject_non_finite_features_and_negative_actuals(self) -> None:
        with self.assertRaises(ValidationError):
            main.ForecastRequest(
                household_id="household-test",
                forecast_date=date(2026, 12, 6),
                features={main._feature_names[0]: float("nan")},
            )

        with self.assertRaises(ValidationError):
            main.ActualConsumptionRequest(
                household_id="household-test",
                forecast_date=date(2026, 12, 6),
                actual_kwh=-0.1,
            )

    @patch("api.main.connect")
    def test_actuals_updates_pending_predictions_only(
        self, connect: MagicMock
    ) -> None:
        connect.return_value = self.connection
        self.cursor.fetchall.return_value = [
            (main.MODEL_NAME, str(main._model_version.version))
        ]
        request = main.ActualConsumptionRequest(
            household_id="household-test",
            forecast_date=date(2026, 12, 6),
            actual_kwh=10.25,
        )

        result = main.record_actual_consumption(request)

        self.assertEqual(result.updated_predictions, 1)
        self.assertEqual(result.actual_kwh, 10.25)
        self.assertEqual(result.model_versions[0].model, main.MODEL_NAME)
        sql, params = self.cursor.execute.call_args.args
        self.assertIn("actual_kwh IS NULL", sql)
        self.assertEqual(params, (10.25, "household-test", date(2026, 12, 6)))

    @patch("api.main.connect")
    def test_actuals_returns_404_when_no_pending_prediction(
        self, connect: MagicMock
    ) -> None:
        connect.return_value = self.connection
        self.cursor.fetchall.return_value = []
        request = main.ActualConsumptionRequest(
            household_id="unknown-household",
            forecast_date=date(2026, 12, 6),
            actual_kwh=10.25,
        )

        with self.assertRaises(HTTPException) as raised:
            main.record_actual_consumption(request)

        self.assertEqual(raised.exception.status_code, 404)

    @patch("api.main.connect")
    def test_model_metrics_returns_evaluated_forecast_metrics(
        self, connect: MagicMock
    ) -> None:
        connect.return_value = self.connection
        self.cursor.fetchone.return_value = (30, 1.5, 2.0, 12.5)

        result = main.forecast_evaluation()

        self.assertEqual(
            result,
            {
                "model": main.MODEL_NAME,
                "version": str(main._model_version.version),
                "evaluated_predictions": 30,
                "mae_kwh": 1.5,
                "rmse_kwh": 2.0,
                "wape_percent": 12.5,
            },
        )
        self.assertIn("actual_kwh IS NOT NULL", self.cursor.execute.call_args.args[0])

    @patch("api.main.forecast_evaluation")
    def test_metrics_exposes_model_and_http_metrics(
        self, forecast_evaluation: MagicMock
    ) -> None:
        forecast_evaluation.return_value = {
            "model": main.MODEL_NAME,
            "version": str(main._model_version.version),
            "evaluated_predictions": 30,
            "mae_kwh": 1.5,
            "rmse_kwh": 2.0,
            "wape_percent": 12.5,
        }

        response = main.metrics()

        self.assertIn("gridpulse_http_requests_total", response.body.decode())
        self.assertIn("gridpulse_forecast_evaluated_predictions", response.body.decode())
        self.assertIn("gridpulse_forecast_mae_kwh", response.body.decode())

    @patch("api.main.connect", side_effect=PsycopgError("database unavailable"))
    @patch("api.main._model.predict", return_value=[12.5])
    def test_predict_reports_database_failure(
        self, predict_model: MagicMock, connect: MagicMock
    ) -> None:
        with self.assertLogs("api.main", level="ERROR") as logged:
            with self.assertRaises(HTTPException) as raised:
                main.predict(self.forecast_request())

        self.assertEqual(raised.exception.status_code, 503)
        predict_model.assert_called_once()
        connect.assert_called_once()
        self.assertIn("Échec de l'enregistrement", logged.output[0])


if __name__ == "__main__":
    unittest.main()
