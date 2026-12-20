"""An internal ledge and an external rim must be scored at fixed columns."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "proof/80-surface"),
    str(ROOT / "pipeline"),
    str(ROOT / ".cache/surface80/deps"),
]
from foreground_trace import select, compare


class TestSurfaceEdgeTrace(unittest.TestCase):
    def test_scale_and_directions(self):
        y, x = np.mgrid[:96, :48]
        for span in (0.03, 1, 62.5):
            scale = 128 / span
            for internal in (True, False):
                shape = y <= 41
                domain = np.ones_like(shape) if internal else shape
                z = span * (0.6 * shape + 0.1)
                probes = select(domain, domain, z, scale, span)
                self.assertEqual(len(probes[0]), 48)
                self.assertTrue(np.all(probes[0] == 41))
                for amount in (0, -11, 6):
                    model = y <= 41 + amount
                    seen = domain if internal else model
                    result = compare(
                        probes, seen, span * (0.6 * model + 0.1), scale, span
                    )
                    self.assertEqual(result["absent"], 0)
                    self.assertEqual(result["silhouette"], 0 if internal else 48)
                    self.assertAlmostEqual(result["median"] * scale, amount)
                    self.assertEqual(result["lostPixels"], max(0, -amount) * 48)
                    self.assertEqual(result["addedPixels"], max(0, amount) * 48)

    def test_missing_surface_counts(self):
        y, x = np.mgrid[:60, :20]
        m = y < 32
        probes = select(m, m, m.astype(float), 52, 1)
        result = compare(probes, m & (x > 8), m.astype(float), 52, 1)
        self.assertEqual(result["absent"], 9)
        self.assertEqual(result["columns"], 20)
        result = compare(probes, np.zeros_like(m), m.astype(float), 52, 1)
        self.assertEqual(result["absent"], 20)
        self.assertIsNone(result["median"])

    def test_invalid_is_not_an_outline(self):
        y, x = np.mgrid[:60, :20]
        m = np.ones_like(y, bool)
        for valid in [m, y != 31, (y < 28) | (y > 36)]:
            p = select(m, valid, (60 - y) / 120, 128, 1)
            self.assertEqual(len(p[0]), 0)
        with self.assertRaises(ValueError):
            select(m, m, np.zeros((10, 20)), 1, 1)

    def test_wrong_range_is_not_a_hit(self):
        y, x = np.mgrid[:60, :20]
        m = np.ones_like(y, bool)
        z = np.where(y <= 24, 0.3, -0.5)
        p = select(m, m, z, 70, 1)
        self.assertEqual(compare(p, m, z - 1, 70, 1)["absent"], 20)


if __name__ == "__main__":
    unittest.main()
