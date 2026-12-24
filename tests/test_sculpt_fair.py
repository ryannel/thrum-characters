"""Synthetic tests for geodesic skirts, surface fairing and cage projection."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import catmull
from harness.fair import metric, curvature, patch, intrinsic, fair
from patch_stack import restrict


class Surface(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-10:11, -10:11].reshape(2, -1)
        self.v = np.column_stack([x, y, 0.0 * x]) * 0.005
        i = np.arange(len(y))[(x < 10) & (y < 10)]
        self.q = i[:, None] + [0, 1, 22, 21]
        self.r = np.hypot(x, y)
        self.w = (self.r <= 6.0).astype(float)

    def test_metric(self):
        L, m = metric(self.v, self.q)
        self.assertAlmostEqual(m.sum(), 0.10**2)
        np.testing.assert_allclose(L @ np.ones(len(m)), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(curvature(self.v, self.q), 0.0, atol=1.0e-8)
        np.testing.assert_allclose(fair(self.v, self.q, self.w), self.v, atol=1.0e-9)

    def test_intrinsic_separation(self):
        v = np.vstack((self.v, self.v + [0, 0, 0.001]))
        q = np.vstack((self.q, self.q + len(self.v)))
        result = intrinsic(v, q, np.r_[self.r == 0, self.r < 0], 0.022)
        self.assertTrue(np.all(np.isinf(result[len(self.v) :])))
        self.assertAlmostEqual(result[221], 0.005)
        self.assertTrue(np.isinf(result[0]))
        self.assertTrue(np.isinf(intrinsic(self.v, self.q, self.r < 0, 0.008)).all())

    def test_seam(self):
        v = self.v.copy()
        v[:, 2] = 0.00045 * np.exp(-(((self.r - 4) / 0.6) ** 2))
        new = fair(v, self.q, self.w, radius=0.010)
        self.assertLess(np.max(abs(new[self.r <= 5, 2])), 0.0003)
        np.testing.assert_array_equal(new[self.w == 0], v[self.w == 0])
        idx, sub = patch(self.q, self.w, rings=3)
        self.assertTrue((np.sort(np.unique(idx[sub])) == np.sort(idx)).all())
        self.assertGreater(len(idx), int(self.w.sum()))

    def test_subdivision_residual(self):
        op, _ = catmull(len(self.v), self.q)
        motion = np.zeros_like(self.v)
        motion[:, 2] = np.maximum(0.0, 1.0 - (self.r / 6.0) ** 2) * 0.001
        desired = op @ motion
        reduced = restrict(self.q, op, desired)
        np.testing.assert_allclose(
            restrict(self.q, op, desired, ridge=0.0, tension=0.0), motion, atol=1.0e-12
        )
        self.assertLess(
            np.linalg.norm(desired - op @ reduced), np.linalg.norm(desired) * 0.01
        )
        detail = desired - op @ reduced
        np.testing.assert_allclose(
            op @ (self.v + reduced) + detail, op @ self.v + desired
        )
        np.testing.assert_array_equal(restrict(self.q, op, desired * 0), 0.0)

    def test_parameters(self):
        with self.assertRaises(ValueError):
            fair(self.v, self.q, self.w, retain=-0.05)
        np.testing.assert_array_equal(fair(self.v, self.q, self.w * 0), self.v)


if __name__ == "__main__":
    unittest.main()
