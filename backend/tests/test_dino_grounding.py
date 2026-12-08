import unittest

from app.services.dino_grounding import normalize_box


class DetectorBoxTests(unittest.TestCase):
    def test_clips_valid_box_to_source_extent(self):
        self.assertEqual(normalize_box([-2, 5, 40, 80], 20, 40), [0.0, 0.125, 1.0, 1.0])

    def test_rejects_invalid_and_empty_boxes(self):
        cases = (
            [0, 1, float("nan"), 5], [5, 1, 0, 5],
            [21, 1, 30, 5], [0, 1, 5, 1],
        )
        for box in cases:
            with self.subTest(box=box):
                self.assertIsNone(normalize_box(box, 20, 40))
