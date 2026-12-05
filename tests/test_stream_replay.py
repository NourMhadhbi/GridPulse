import unittest

import pandas as pd

from scripts.compact_stream_replay import deduplicate_events


class StreamReplayTests(unittest.TestCase):
    def test_deduplicate_events_keeps_one_identical_row_per_replay_key(self) -> None:
        event = {
            "replay_id": "replay-1",
            "household_id": "MAC000001",
            "day": "2014-01-01",
            "consumption_kwh": 1.25,
            "reading_count": 48,
            "usable": True,
        }
        events = pd.DataFrame([event, event])

        result = deduplicate_events(events)

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0].to_dict(), event)

    def test_deduplicate_events_rejects_conflicting_rows_for_same_key(self) -> None:
        first = {
            "replay_id": "replay-1",
            "household_id": "MAC000001",
            "day": "2014-01-01",
            "consumption_kwh": 1.25,
            "reading_count": 48,
            "usable": True,
        }
        second = {**first, "consumption_kwh": 2.5}

        with self.assertRaisesRegex(ValueError, "valeurs contradictoires"):
            deduplicate_events(pd.DataFrame([first, second]))

    def test_deduplicate_events_rejects_missing_replay_keys(self) -> None:
        event = {
            "replay_id": None,
            "household_id": "MAC000001",
            "day": "2014-01-01",
            "consumption_kwh": 1.25,
            "reading_count": 48,
            "usable": True,
        }

        with self.assertRaisesRegex(ValueError, "clé de rejeu incomplète"):
            deduplicate_events(pd.DataFrame([event]))


if __name__ == "__main__":
    unittest.main()
