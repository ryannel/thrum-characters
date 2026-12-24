"""Known shape, false placement and the detector's four-cell error."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.field_support import scan, profile, supported, diagonal


class Groove(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((40, 80))
        self.x = (x - 39.5) * 0.16
        self.y = y
        self.step = 0.16
        self.lines = scan(self.x < 0, self.x > 0, 0.16)

    def evaluate(self, offset=0.0, drift=0.0, slope=0.0, holes=False):
        x = self.x - offset
        z = -np.exp(-2.0 * x**2) + drift + slope * x
        normal = np.stack(
            [-4 * x * np.exp(-2 * x**2), np.zeros_like(x), np.ones_like(x)], axis=-1
        )
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        valid = np.abs(x) > 0.4 if holes else np.ones(x.shape, bool)
        return profile(
            self.lines, SimpleNamespace(z=z, normal=normal, valid=valid), self.step
        )

    def test_exact_and_depth_gauge(self):
        a, b = self.evaluate(), self.evaluate(drift=321, slope=3)
        for k in ("turn", "depth"):
            self.assertEqual(supported([a[k], b[k]])["status"], "localized")
            self.assertAlmostEqual(a[k]["center"], b[k]["center"])
            self.assertEqual(a[k]["peak_mm"], 0.0)

    def test_conflicting_repeat_and_flat_surface(self):
        a, b = self.evaluate(), self.evaluate(offset=1.28)
        for k in ("turn", "depth"):
            self.assertEqual(supported([a[k], b[k]])["status"], "unresolved")
            self.assertEqual(supported([a[k], None])["status"], "insufficient")
            self.assertEqual(
                supported([dict(a[k], center=0.0, flank=0.0)])["status"], "unresolved"
            )

    def test_missing_support(self):
        self.assertFalse(self.evaluate(holes=True))
        self.assertIsNone(scan(self.x < -2, self.x > 2, self.step))
        self.assertIsNone(scan(self.x < 0, (self.x > 0) & (self.y % 4 == 0), self.step))
        self.assertIsNone(scan(self.x > 0, self.x < 0, self.step))
        self.assertIsNone(scan(self.x < 0, (self.x > 0) & (self.x < 1.6), self.step))
        with self.assertRaises(ValueError):
            scan(self.x, self.x < 0, self.step)

    def test_raw_direction_reverses(self):
        y, x = np.indices(self.x.shape)
        mask = x >= 0
        z = 0.3 * np.cos(np.pi * 0.5 * (x - y) + 0.3) + x * 1.3 - y**2
        a = diagonal(z, mask)
        b = diagonal(z[:, ::-1], mask)
        self.assertAlmostEqual(a["minus"], 0.3)
        self.assertAlmostEqual(a["plus"], 0)
        self.assertAlmostEqual(a["minus"], b["plus"])
        self.assertIsNone(diagonal(z, ~mask))
