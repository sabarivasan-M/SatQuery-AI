import unittest

import numpy as np

from app.services.sar_flood import flood_question_intent, summarize_flood_question


class FloodQuestionTests(unittest.TestCase):
    def test_coverage_and_location_describe_the_actual_mask(self):
        valid = np.ones((9, 9), dtype=bool)
        valid[0, :] = False
        prediction = np.zeros_like(valid)
        prediction[1:3, 0:3] = True
        result = summarize_flood_question("Where is the flooding and what percentage does it cover?", prediction, valid)
        self.assertEqual(result["flood_pixel_count"], 6)
        self.assertEqual(result["valid_pixel_count"], 72)
        self.assertEqual(result["peak_image_sectors"], ["upper left"])
        self.assertIn("8.3%", result["answer"])

    def test_empty_prediction_does_not_claim_absence(self):
        predicted = np.zeros((3, 3), dtype=bool)
        result = summarize_flood_question("Is there flooding?", predicted, np.ones_like(predicted))
        self.assertIn("did not label", result["answer"])
        self.assertEqual(result["peak_image_sectors"], [])

    def test_unsupported_area_and_change_questions_are_rejected(self):
        for question in (
            "How many hectares were flooded?", "Has flooding increased since before?",
            "Is the flood extent more than 20 percent?", "Is there a bridge?",
        ):
            with self.subTest(question=question), self.assertRaises(ValueError):
                flood_question_intent(question)
