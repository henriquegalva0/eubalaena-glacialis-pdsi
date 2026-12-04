import unittest

import numpy as np
import pandas as pd

from src.events import FIRST_CENTER, STEP, detect_peaks, evaluate, match_one_to_one


def at(seconds):
    """Índice da janela cujo centro está em `seconds`."""
    return int(round((seconds - FIRST_CENTER) / STEP))


def truth(confirmed=(), uncertain=()):
    return pd.DataFrame({
        "timestamp": [*confirmed, *uncertain],
        "uncertain": [False] * len(confirmed) + [True] * len(uncertain),
    })


class PeakTests(unittest.TestCase):
    def test_long_run_above_threshold_yields_one_peak_per_local_maximum(self):
        scores = np.full(200, 0.6)
        scores[at(20)], scores[at(40)] = 0.9, 0.8
        peaks, _ = detect_peaks(scores, 0.5, min_gap_s=2.0)
        self.assertIn(20.0, peaks)
        self.assertIn(40.0, peaks)

    def test_min_gap_keeps_the_higher_of_two_close_peaks(self):
        scores = np.zeros(40)
        scores[at(10)], scores[at(11)] = 0.9, 0.7
        np.testing.assert_allclose(detect_peaks(scores, 0.5, min_gap_s=2.0)[0], [10.0])
        np.testing.assert_allclose(detect_peaks(scores, 0.5, min_gap_s=0.5)[0], [10.0, 11.0])

    def test_peak_on_first_and_last_window_is_detected(self):
        scores = np.zeros(20)
        scores[0], scores[-1] = 0.9, 0.8
        peaks, _ = detect_peaks(scores, 0.5, min_gap_s=1.0)
        np.testing.assert_allclose(peaks, [FIRST_CENTER, FIRST_CENTER + 19 * STEP])

    def test_nothing_above_threshold(self):
        self.assertEqual(len(detect_peaks(np.full(10, 0.2), 0.5, 1.0)[0]), 0)


class MatchingTests(unittest.TestCase):
    def test_each_annotation_pairs_with_at_most_one_detection(self):
        np.testing.assert_array_equal(match_one_to_one([10.0, 10.5], [10.2]), [0, -1])

    def test_maximum_matching_beats_greedy_nearest(self):
        # O mais próximo de 10.9 seria 11.0, mas assim 9.95 ficaria sem par.
        np.testing.assert_array_equal(match_one_to_one([10.0, 10.9], [9.95, 11.0], 1.0), [0, 1])

    def test_outside_tolerance_does_not_pair(self):
        np.testing.assert_array_equal(match_one_to_one([10.0], [11.5], 1.0), [-1])


class EvaluateTests(unittest.TestCase):
    def test_whole_recording_above_threshold_is_not_a_single_event(self):
        # O caso que a regra por intervalo aceitava: tudo acima do limiar.
        scores = np.full(at(600) + 1, 0.6)
        for second in (100, 300, 500):
            scores[at(second)] = 0.9
        result = evaluate({"f": scores}, {"f": truth(confirmed=[100.2])}, 0.5, 2.0, hours=1.0)
        # A regra por intervalo veria um único evento de 600 s e nenhum falso alarme.
        self.assertEqual((result["tp"], result["fp"], result["candidates"]), (1, 2, 3))
        self.assertLessEqual(result["timestamp_abs_p95_s"], 1.0)

    def test_possible_call_is_neither_hit_nor_false_alarm(self):
        scores = np.zeros(at(60) + 1)
        scores[at(10)], scores[at(30)], scores[at(50)] = 0.9, 0.9, 0.9
        result = evaluate({"f": scores}, {"f": truth(confirmed=[10.3], uncertain=[29.8])}, 0.5, 2.0, hours=0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["ignored_uncertain"]), (1, 1, 0, 1))
        self.assertEqual(result["candidates"], 3)
        self.assertEqual(result["false_alarms_per_hour"], 2.0)

    def test_missed_call_counts_as_false_negative(self):
        scores = np.zeros(at(60) + 1)
        result = evaluate({"f": scores}, {"f": truth(confirmed=[20.0])}, 0.5, 2.0, hours=1.0)
        self.assertEqual((result["tp"], result["fn"], result["recall"]), (0, 1, 0.0))


if __name__ == "__main__":
    unittest.main()
