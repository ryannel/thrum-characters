"""Projection, differential and robust skull registration for generated frames."""

import unittest
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens, apply, invert, similarity


class Registration(unittest.TestCase):
    def test_roundtrip(self):
        rand = np.random.default_rng(42)
        points = rand.normal(size=(83, 3)) * 127 + [0, 1540, 43]
        c = Lens(
            np.array([690, 772]),
            Rotation.from_rotvec([0.16, 0.19, -0.032]).as_matrix(),
            np.array([3, 842, 9]),
            2.8,
            np.array([345, 1974]),
            0.00017,
        )
        np.testing.assert_allclose(c.back(c.project(points)), points, atol=1e-10)
        v = rand.normal(size=points.shape)
        dp = c.project(points + v * 0.00001) - c.project(points - v * 0.00001)
        np.testing.assert_allclose(
            dp[:, :2] / 0.00002,
            np.einsum("ijk,ik->ij", c.differential(points), v),
            atol=2e-7,
        )

    def test_outliers(self):
        rng = np.random.default_rng(528)
        x = rng.random((140, 2)) * 700
        m = np.array([[0.97, -0.017, 12], [0.017, 0.97, -31]])
        y = apply(m, x)
        np.testing.assert_allclose(apply(invert(m), y), x, atol=2e-10)
        y[:22] += [25.0, 26.0]
        mat, err = similarity(x, y, np.ones(len(x)))
        self.assertLess(err[22:].max(), 0.05)
        np.testing.assert_allclose(mat, m, atol=0.04)

    def test_collapse(self):
        with self.assertRaises(ValueError):
            similarity(np.zeros((4, 2)), np.zeros((4, 2)), np.ones(4))
