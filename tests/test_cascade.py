import unittest

import numpy as np
import pandas as pd

from src.cascade import (_longest_run, candidate_times, contour_features, label_candidates, operating_point)
from src.course_demos import make_signal
from src.events import FIRST_CENTER, STEP


def at(seconds):
    return int(round((seconds - FIRST_CENTER) / STEP))


class CascadeTests(unittest.TestCase):
    def test_peaks_from_both_detectors_merge_and_keep_cnn_time(self):
        cnn, template = np.zeros(at(60) + 1), np.zeros(at(60) + 1)
        cnn[at(10)], template[at(10.5)] = 0.9, 0.5   # mesmo evento: fica o horário da CNN
        template[at(30)] = 0.5                       # só o molde
        cnn[at(50)] = 0.9                            # só a CNN
        np.testing.assert_allclose(candidate_times(cnn, template, 0.4, 0.3), [10.0, 30.0, 50.0])

    def test_labels_confirmed_possible_and_false(self):
        truth = pd.DataFrame({"timestamp": [10.2, 30.1], "uncertain": [False, True]})
        np.testing.assert_array_equal(label_candidates(np.array([10.0, 30.0, 50.0]), truth), [1, -1, 0])

    def test_operating_point_respects_budget(self):
        probabilities = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        labels = np.array([1, 0, 1, 0, 1])
        point = operating_point(probabilities, labels, n_confirmed=4, hours=1.0, budget=1)
        self.assertEqual((point["tp"], point["fp"]), (2, 1))
        self.assertAlmostEqual(point["threshold"], 0.7)

    def test_longest_run_allows_one_frame_gap(self):
        mask = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1], dtype=bool)
        self.assertEqual(_longest_run(mask, allow_gap=1), (1, 5))

    def test_contour_of_synthetic_upcall_rises(self):
        features = contour_features(np.stack([make_signal()]))
        self.assertGreater(features.loc[0, "inclinacao_hz_s"], 50)
        self.assertGreater(features.loc[0, "f_fim_hz"], features.loc[0, "f_inicio_hz"])


if __name__ == "__main__":
    unittest.main()
