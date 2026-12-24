"""Known sharp edges, soft occlusions and ambiguous observations."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.aperture_conflict import assess, classify, distance


def example(bottom=44):
    y, x = np.indices((92, 118))
    band = (x >= 21) & (x <= 98)
    tooth = (y < bottom) & (y >= 6) & band
    rgb = np.full((*y.shape, 3), 32, dtype=np.uint8)
    rgb[tooth] = 207
    return rgb, tooth & (y < bottom - 2), tooth, band & (y >= bottom + 2)


class TestGap(unittest.TestCase):
    def test_change_in_upper_visibility(self):
        base = classify(*example())
        shifted = classify(*example(28))
        self.assertTrue(np.all(shifted.eligible[30:95]))
        self.assertFalse(base.eligible[:15].any())
        self.assertIsNone(assess(base.solid, base.open)["point"])
        result = assess(base.solid, shifted.open)
        self.assertGreater(result["shared"], 500)
        self.assertGreaterEqual(result["margin"], 5)
        x, y = result["point"]
        self.assertTrue(base.solid[y, x] and shifted.open[y, x])

    def test_no_negative_from_hidden_edge_or_tone(self):
        rgb, core, mask, free = example()
        self.assertFalse(classify(rgb, core, mask, free & False).open.any())
        self.assertFalse(classify(rgb, core & False, mask, free).open.any())
        rgb[:] = 124
        self.assertFalse(classify(rgb, core, mask, free).open.any())
        with self.assertRaises(ValueError):
            classify(rgb, core, mask, core)
        with self.assertRaises(ValueError):
            classify(rgb, core, mask, free, depth=21)

    def test_distance_truncates_at_boundary(self):
        full = np.ones((7, 13), bool)
        d = distance(full)
        self.assertEqual(d.max(), 4)
        self.assertEqual(d.min(), 1)
        with self.assertRaises(ValueError):
            assess(full, full.T)
        with self.assertRaises(ValueError):
            distance(full.astype("B"))
