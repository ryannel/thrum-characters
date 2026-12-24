"""Exercise the contact slider on a synthetic, closed quad tube."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.clearance import make, limit_operator
from harness.elastic import all_halves
from harness.surface import ratio


def tube():
    n, m = 64, 32
    u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(m) * 2 * np.pi / m)
    r = 0.12 + 0.05 * np.cos(v)
    pts = np.stack([r * np.cos(u), r * np.sin(u), 0.05 * np.sin(v)], axis=2).reshape(
        -1, 3
    )
    idx = np.arange(m * n).reshape(m, n)
    a = np.roll(idx, -1, 1)
    q = np.stack((idx, a, np.roll(a, -1, 0), np.roll(idx, -1, 0)), 2).reshape(-1, 4)
    return pts, q, idx[2:5, 3:6].ravel()


class ClearanceTests(unittest.TestCase):
    def test_limit_calibration_and_small_support(self):
        v, q, core = tube()
        slider = make(v, q, core, "test")
        L = limit_operator(q, len(v))
        self.assertAlmostEqual(slider.height(L @ slider.change), 1.0)
        self.assertLess(np.count_nonzero(np.linalg.norm(slider.change, axis=1)), 75)
        for t in np.linspace(-slider.bound, slider.bound, 9):
            edited = v + t * slider.change
            self.assertAlmostEqual(slider.height(L @ edited) - slider.height(L @ v), t)
            self.assertGreaterEqual(ratio(v, edited, all_halves(q)).min(), 0.4999)
        np.testing.assert_array_equal(v + slider.change * 0, v)

    def test_rotated_patch(self):
        v, q, core = tube()
        R = Rotation.from_euler("zyx", [0.4, 0.15, -1.3]).as_matrix()
        original = make(v, q, core, "test")
        changed = make(v @ R + [0.7, 2, 1], q, core, "test")
        np.testing.assert_allclose(changed.change, original.change @ R, atol=1.0e-12)
        self.assertEqual(changed.bound, original.bound)

    def test_reject_invalid(self):
        v, q, core = tube()
        for bad in (core[:1], np.arange(len(v))):
            with self.assertRaises(ValueError):
                make(v, q, bad, "test")
        with self.assertRaises(ValueError):
            make(v, q, core, "test", bound=3)
