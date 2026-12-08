import unittest

import numpy as np

from app.services.directional_change import building_targets, ordered_features, summarize_directions


class DirectionalChangeTests(unittest.TestCase):
    def test_building_gain_loss_and_unlabeled_transitions(self):
        before = np.array([[2, 5, 5, 0, 0]])
        after = np.array([[5, 2, 5, 5, 0]])
        np.testing.assert_array_equal(building_targets(before, after), [[1, 2, 0, 255, 0]])
        np.testing.assert_array_equal(building_targets(after, before), [[2, 1, 0, 255, 0]])

    def test_negative_net_change_is_reported(self):
        prediction = np.array([[1, 0, 2], [2, 2, 1]])
        valid = np.array([[True, True, True], [True, True, False]])
        result = summarize_directions(prediction, valid)
        self.assertEqual(result, {"gain_pixels": 1, "loss_pixels": 3, "net_building_pixels": -2, "valid_pixels": 5})

    def test_reversing_dates_negates_signed_features_only(self):
        before = np.zeros((3, 2, 2), dtype=np.uint16)
        after = np.ones_like(before) * 100
        valid = np.ones((2, 2), dtype=bool)
        normal = ordered_features(before, after, valid)
        reverse = ordered_features(after, before, valid)
        np.testing.assert_array_equal(normal[:3], -reverse[:3])
        np.testing.assert_array_equal(normal[3:], reverse[3:])
