"""Parametric tests for front eye measurement and safe fitting proposals."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.iris import estimate
from harness.canthus import roll


class Eyes(unittest.TestCase):
    def portrait(self):
        points = np.zeros((478, 2))
        points[[468, 473]] = [[89, 90], [399, 90]]
        y, x = np.mgrid[:180, :490]
        d = np.minimum(np.hypot(x - 90, y - 89), np.hypot(x - 400, y - 89)) * 0.2
        a = np.select([d < 1.6, d < 6.2], [11.0, 66.0], 202.0)
        # Top and bottom cut across the iris. A false bright feature crosses
        # some pupil rays but is not evidence for the entire circumference.
        a[(y < 67) | (y > 110)] = 107
        a[(x - 96) ** 2 + (y - 85) ** 2 < 5] = 221
        return np.repeat(a[..., None], 3, axis=-1), points

    def test_radius(self):
        rgb, p = self.portrait()
        fit = estimate(rgb, p, 62.0)
        self.assertAlmostEqual(fit["pitch"], 0.2)
        for side in fit["eyes"].values():
            self.assertAlmostEqual(side["pupil"]["radius_mm"], 1.6, delta=0.18)
            self.assertAlmostEqual(side["iris"]["radius_mm"], 6.2, delta=0.16)

    def test_unobservable(self):
        rgb, p = self.portrait()
        with self.assertRaises(ValueError):
            estimate(np.ones_like(rgb), p, 62.0)
        with self.assertRaises(ValueError):
            estimate(rgb, p * 0.3, 62.0)
        p[468, 0] = 2.0
        with self.assertRaises(ValueError):
            estimate(rgb, p, 62.0)

    def test_reversible(self):
        rng = np.random.default_rng(2026)
        c = np.array([0.03, 1.56, 0.14])
        radius = np.array([0.012, 0.011, 0.0127])
        v = c + rng.normal(size=(28, 3)) * radius
        a = rng.uniform(-0.28, 0.28, 28)
        for sign in (-1, 1):
            t = v + roll(v, c, radius, sign, a)
            np.testing.assert_allclose(
                np.linalg.norm((v - c) / radius, axis=1),
                np.linalg.norm((t - c) / radius, axis=1),
                atol=2e-13,
            )
            np.testing.assert_allclose(t + roll(t, c, radius, sign, -a), v, atol=2e-14)
