import unittest

import numpy as np

from app.services.optical_change import answer_change_question, change_question_intent, pair_features
from scripts.evaluate_cdvqa_building import answer_building_question


class OpticalChangeFeatureTests(unittest.TestCase):
    def test_mask_questions_use_only_valid_pixels(self):
        valid = np.ones((9, 9), dtype=bool)
        valid[0, :] = False
        mask = np.zeros_like(valid)
        mask[:3, :3] = True
        self.assertEqual(change_question_intent("Where is possible change?"), "location")
        self.assertIn("upper left", answer_change_question("location", mask, valid))
        self.assertIn("6 of 72", answer_change_question("coverage", mask, valid))
        self.assertIn("did not flag", answer_change_question("presence", mask & ~valid, valid))

    def test_binary_change_rejects_semantic_and_forecast_questions(self):
        for query in ("Did building cover increase?", "What changed?", "Will anything change tomorrow?"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                change_question_intent(query)

    def test_direction_question_uses_net_not_gross_gain(self):
        self.assertEqual(answer_building_question("decrease_or_not", -3), "yes")
        self.assertEqual(answer_building_question("increase_or_not", -3), "no")
        self.assertEqual(answer_building_question("increase_or_not", 0), "no")

    def test_features_are_order_invariant_for_binary_change(self):
        before = np.arange(27, dtype=np.uint16).reshape(3, 3, 3)
        after = before.copy()
        after[:, 1, 1] += 50
        valid = np.ones((3, 3), dtype=bool)
        features = pair_features(before, after, valid)
        np.testing.assert_array_equal(features, pair_features(after, before, valid))
        self.assertGreater(features[:3, 1, 1].min(), 0)
        self.assertEqual(features[:3, 0, 0].max(), 0)

    def test_invalid_pixels_are_excluded_and_empty_overlap_is_rejected(self):
        before = np.ones((3, 3, 3), dtype=np.uint16)
        after = before * 2
        valid = np.ones((3, 3), dtype=bool)
        valid[0, 0] = False
        self.assertFalse(pair_features(before, after, valid)[:, 0, 0].any())
        with self.assertRaises(ValueError):
            pair_features(before, after, np.zeros_like(valid))
