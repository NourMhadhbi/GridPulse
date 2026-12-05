import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

import pandas as pd

from scripts.predict_stream_replay import (
    event_keys,
    request_prediction,
    wait_for_stream_events,
)


class StreamPredictionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.event = {
            "replay_id": "replay-1",
            "household_id": "MAC000001",
            "day": "2014-01-01",
            "consumption_kwh": 1.25,
            "reading_count": 48,
            "usable": True,
            "features_json": "{\"feature\": 1.0}",
        }

    def test_wait_for_stream_events_deduplicates_published_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stream_output = Path(directory)
            batch = stream_output / "batch_id=0"
            batch.mkdir()
            pd.DataFrame([self.event, self.event]).to_parquet(
                batch / "part-00000.parquet",
                index=False,
            )

            result = wait_for_stream_events(
                pd.DataFrame([self.event]),
                stream_output,
                timeout_seconds=1,
                poll_interval_seconds=1,
            )

        self.assertEqual(len(result), 1)
        self.assertEqual(
            event_keys(result),
            {("replay-1", "MAC000001", "2014-01-01")},
        )

    def test_wait_for_stream_events_rejects_unusable_input_events(self) -> None:
        event = {**self.event, "usable": False}

        with self.assertRaisesRegex(ValueError, "non utilisables"):
            wait_for_stream_events(
                pd.DataFrame([event]),
                Path("unused"),
                timeout_seconds=1,
                poll_interval_seconds=1,
            )

    @patch("scripts.predict_stream_replay.urlopen")
    def test_request_prediction_uses_non_persisting_api_route(
        self, urlopen: unittest.mock.MagicMock
    ) -> None:
        response = unittest.mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = json.dumps(
            {"prediction_kwh": 2.5, "model": "gridpulse-forecast", "version": "1"}
        ).encode()
        urlopen.return_value = response

        result = request_prediction(
            "http://api:8000",
            "MAC000001",
            "2014-01-01",
            {"feature": 1.0},
            ["feature"],
        )

        self.assertEqual(result["prediction_kwh"], 2.5)
        request = urlopen.call_args.args[0]
        self.assertIsInstance(request, Request)
        self.assertEqual(request.full_url, "http://api:8000/predict?persist=false")
        self.assertEqual(
            json.loads(request.data),
            {
                "household_id": "MAC000001",
                "forecast_date": "2014-01-01",
                "features": {"feature": 1.0},
            },
        )


if __name__ == "__main__":
    unittest.main()
