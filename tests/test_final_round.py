import unittest

import numpy as np
import pandas as pd

from src.long_recording import BlockResampler
from src.preprocessing import resample
from src.final_round import COLUMNS, event_metrics, source_intervals, truth_in_coverage


class FinalRoundTests(unittest.TestCase):
    def test_resampling_at_the_ne_offshore_rate_preserves_block_boundaries(self):
        signal = np.random.default_rng(42).normal(size=37_777)
        converter = BlockResampler(10_000)
        pieces = [converter.push(block) for block in np.array_split(signal, 11)]
        converted = np.concatenate([*pieces, converter.finish()])
        np.testing.assert_allclose(converted, resample(signal, 10_000), atol=1e-12)

    def test_selected_event_can_be_rematched_after_a_closer_event_is_rejected(self):
        truth = pd.DataFrame({"timestamp": [10.0], "uncertain": [False]})
        selected = pd.DataFrame({"timestamp": [10.75]})
        stats, labels = event_metrics(selected, truth, seconds=3600, tolerance=1.0)
        self.assertEqual((stats["tp"], stats["fp"], stats["fn"]), (1, 0, 0))
        self.assertEqual(labels.tolist(), [1])

    def test_possible_calls_are_counted_in_workload(self):
        truth = pd.DataFrame({"timestamp": [10.0, 20.0], "uncertain": [False, True]})
        selected = pd.DataFrame({"timestamp": [20.5, 40.0]})
        stats, _ = event_metrics(selected, truth, seconds=3600, tolerance=1.0)
        self.assertEqual((stats["tp"], stats["fp"], stats["possible"], stats["candidates"]), (0, 1, 1, 2))

    def test_midnight_and_gaps_in_coverage(self):
        protocol = {"day_start_utc": "2014-09-26T00:00:00Z",
                    "audio": [{"start_utc": "2014-09-25T23:00:00Z"},
                              {"start_utc": "2014-09-26T01:00:04Z"}]}
        spans = source_intervals(protocol)
        self.assertEqual(spans, [(-3600, 0, 3600), (3604, 3604, 10804)])
        calls = pd.DataFrame([
            (f"2014-09-26T01:00:{s:02d}Z", f"2014-09-26T01:00:{s + 1:02d}Z", "Detected", "RIWH")
            for s in (1, 5)
        ], columns=[*COLUMNS, "Species"])
        truth, gaps = truth_in_coverage(calls, protocol["day_start_utc"], spans)
        self.assertEqual(gaps, 1)
        self.assertEqual(truth["timestamp"].tolist(), [3605.5])
