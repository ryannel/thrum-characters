import sys
import unittest
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.tissue_motion import Tangents
from inspection.dynamics import stretch


class Tissue(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0, 0, 0], [1, 0, 0], [1.2, 0.3, 0.2], [0, 2.0, -0.3]])
        self.t = np.array([[0, 1, 2], [0, 2, 3]])
        self.a = Tangents(self.x, self.t, sparse.eye(4))

    def test_isotropic(self):
        d = 0.45 * self.x + np.array([3.0, 8.0, 12.0])
        np.testing.assert_allclose(self.a.change(d), 0.45)
        A, b = self.a.support(d, 0.35)
        np.testing.assert_allclose(A @ d.ravel(), 0.45)
        np.testing.assert_allclose(b, 0.35)
        self.assertIsNone(self.a.support(d, 0.6))
        self.assertAlmostEqual(
            np.sum(d * (self.a.energy() @ d)), self.a.area.sum() * 2 * 0.45**2
        )

    def test_bounds_and_support(self):
        gen = np.random.default_rng(116)
        for _ in range(24):
            d = gen.normal(size=self.x.shape)
            speed = self.a.change(d)
            A, b = self.a.support(d, 0.5, 1)
            self.assertAlmostEqual(float((A @ d.ravel())[0]), max(speed))
            u = d * (0.37 / max(speed))
            S = stretch(self.x, self.x + u, self.t)
            self.assertTrue(
                np.all(S[:, 0] >= 0.63 - 1.0e-10) and np.all(S[:, 1] <= 1.37 + 1.0e-10)
            )
            self.assertLess(float((A @ u.ravel())[0]), b[0])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            self.a.support(self.x, 1)
        with self.assertRaises(ValueError):
            self.a.change(self.x[:3])
        with self.assertRaises(ValueError):
            Tangents(self.x, self.t + 1, sparse.eye(4))
