import unittest

import numpy as np

from scripts.turnaround_evidence import measure, overlap


class Turnaround(unittest.TestCase):
    def setUp(self):
        self.sheet = np.full((100, 220, 3), 232, dtype=np.uint8)
        for x in (10, 71, 110, 178):
            self.sheet[6:94, x:x+25] = 100

    def test_spacing_does_not_change_outline(self):
        result = measure(self.sheet, 28)
        self.assertEqual(result['heights'], [88]*4)
        self.assertEqual(result['profileIoU'], 1.)
        self.sheet[90:94, 178:203] = 232
        result = measure(self.sheet, 28)
        self.assertEqual(result['floorSpreadPx'], 4)
        self.assertLess(result['profileIoU'], 1.)

    def test_opposite_sides_are_reflected(self):
        mask = np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1]], bool)
        self.assertEqual(overlap(mask, mask[:, ::-1]), 1.)
        self.assertLess(overlap(mask, mask), 1.)

    def test_missing_and_cropped_views(self):
        self.sheet[0:8, 20:25] = 100
        with self.assertRaisesRegex(ValueError, 'cropped'):
            measure(self.sheet, 28)
        with self.assertRaisesRegex(ValueError, 'four separate'):
            measure(self.sheet[:, 45:], 28)
