"""Synthetic tests of the orbital glide and visibility inequalities."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.lid_motion import Planes, glide, strips, extremum, contacts, shell, spline


class Glide(unittest.TestCase):
    def test_radius_preserved(self):
        r = np.array([13.4, 12.7, 12.1])
        x = np.array(
            [[0.0, -4.0, 12.0], [2.5, -3.0, 11.0], [-17.0, 1.0, 0.0], [0, 2.0, -10.0]]
        )
        y = glide(x, r, 1.35)
        np.testing.assert_allclose(
            np.linalg.norm(x / r, axis=1), np.linalg.norm(y / r, axis=1)
        )
        np.testing.assert_allclose(y[2:], x[2:])
        self.assertGreater(y[0, 1], x[0, 1] + 1.0)

    def test_closed_chart(self):
        ring = np.arange(12 * 28).reshape(-1, 28)
        pocket = np.vstack([ring[0], np.arange(12 * 28, 22 * 28).reshape(-1, 28)])
        n = pocket.max() + 1
        H, G = list(strips(ring, pocket, n))
        rng = np.random.default_rng(42)
        y = rng.normal(size=(n, 3))
        a, b = [(P @ y).reshape(*sh, 3) for P, sh in [H, G]]
        np.testing.assert_allclose(a[:, -1], b[:, 0])
        np.testing.assert_allclose(a[:, 0], b[:, -1])
        for P, _ in (H, G):
            np.testing.assert_allclose(P @ np.ones(n), 1.0)
        _, w = spline(np.arange(-1.0, 4.0, 0.25))
        np.testing.assert_allclose(w.sum(1), 1.0)

    def test_lower_edge(self):
        v = np.array(
            [[0.0, 1.5, 0.0], [4.0, 1.5, 0.0], [0.0, 3.0, 1.0], [4.0, -1.0, 1.0]]
        )
        x = np.array([-5.0, 0.5, 2.0, 3.0, 9.0])
        A, active, slope = extremum(v, (2, 2), 1, x)
        np.testing.assert_array_equal(active, [False, True, True, True, False])
        np.testing.assert_allclose((A @ v)[active, 1], [1.5, 1.0, 0.0])
        np.testing.assert_allclose(slope[active], [0.0, -1.0, -1.0])

    def test_plane_gradient(self):
        rng = np.random.default_rng(483)
        plane = Planes(13)
        J = sparse.csr_matrix(rng.normal(size=(27, 13)))
        plane.add(J, rng.normal(size=(27, 3)), rng.normal(size=27), rng.random(27))
        plane.seal()
        x = rng.normal(size=(13, 3))
        u = rng.normal(size=x.shape)
        a, g = plane.evaluate(x)
        h = 1.0e-6
        numeric = (plane.evaluate(x + u * h)[0] - plane.evaluate(x - u * h)[0]) / (
            2 * h
        )
        self.assertAlmostEqual(numeric, float(np.sum(g * u)), places=5)

    def test_globe(self):
        v = np.array([[0.0, 1.0, 12.5], [-1.0, -1.0, 12.5], [1.0, -1.0, 12.5]])
        r = np.full(3, 12.0)
        planes = Planes(3)
        motion = np.zeros_like(v)
        shell(
            planes,
            v,
            sparse.eye(3, format="csr"),
            r,
            np.array([[0, 1, 2]]),
            motion,
            1.0,
            0.22,
            5.0,
        )
        planes.seal()
        self.assertAlmostEqual(planes.evaluate(motion)[0], 0.0)
        x = motion - [0.0, 0.0, 0.31]
        self.assertLess(planes.evaluate(x)[1][:, 2].max(), 0.0)

    def test_close_segments(self):
        v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        v = np.vstack((v, v + [0.0, 0.0, 0.15]))
        p = Planes(6)
        d = np.zeros_like(v)
        contacts(
            p,
            v,
            sparse.eye(6, format="csr"),
            np.arange(6).reshape(2, 3),
            np.arange(2),
            d,
            0.5,
            0.035,
            3.0,
        )
        p.seal()
        self.assertEqual(p.evaluate(d)[0], 0.0)
        d[:3, 2] += 0.14
        self.assertGreater(p.evaluate(d)[0], 0.0)
