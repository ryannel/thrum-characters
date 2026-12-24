import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pipeline"))
from harness.stage import Lens
from inspection.dense_match import fundamental
from inspection.ray_motion import strip, difference, support


class CrossView(unittest.TestCase):
    def test_strip_is_minimax_and_respects_missing_observations(self):
        points = np.array([[0, 0], [12, 0], [10, 4], [0, 4]], float)
        x = np.stack((points, points, points, points))
        x[1, 2:] = np.nan
        x[2] = [15.0, 3.0]
        x[3] = np.nan
        a = strip(x)
        np.testing.assert_array_equal(a.count, [4, 2, 4, 0])
        np.testing.assert_allclose(a.radius, [2.0, np.nan, 0.0, np.nan])
        np.testing.assert_allclose(np.abs(a.residual(x)[0]), 2.0)
        self.assertTrue(np.isnan(a.normal[2]).all())
        x[1, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            strip(x)

    def test_ray_changes_depth_and_material(self):
        def cam(k):
            R = Rotation.from_euler("yx", [0.6 * k, 0.32 * k]).as_matrix()
            return Lens(
                np.array([2048, 2560]),
                R,
                np.array([12 * k, 0.0, 5.0]),
                5.8 + k,
                np.array([1017.0 - 260 * k, 870.0]),
                0.0007,
            )

        a, b = cam(0), cam(1)
        p = np.random.default_rng(625).uniform([550, 590], [1350, 1470], (125, 2))
        q = np.stack(
            [
                b.project(a.back(np.c_[p, np.full(len(p), d)]))[:, :2]
                for d in (-30.0, 5.0, 12.0, 44.0)
            ],
            axis=1,
        )
        f = fundamental(a, b)
        np.testing.assert_allclose(strip(q).radius, 0.0, atol=1.0e-8)
        m = difference([f], p, q[:, 0], q[:, 2])
        np.testing.assert_allclose(m.across, 0.0, atol=1.0e-8)
        self.assertGreater(np.abs(m.along).min(), 50)
        # Displace a single view of a single pose across the permitted direction.
        n = np.c_[p, np.ones(len(p))] @ f[:2].T
        n /= np.linalg.norm(n, axis=1)[:, None]
        q[:, 2] += 24 * n
        np.testing.assert_allclose(strip(q).radius, 12.0, atol=1.0e-8)
        np.testing.assert_allclose(
            difference([f], p, q[:, 0], q[:, 2]).minimum, 24.0, atol=1.0e-8
        )
        # A common offset in both poses in the destination cancels.
        np.testing.assert_allclose(
            difference([f], p, q[:, 0] + 400, q[:, 2] + 400).minimum, 24.0, atol=1.0e-8
        )

    def test_allowance_and_degenerate_line(self):
        F = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        a = np.array([[0.0, 0.0]])
        b = np.array([[4.0, 3.0]])
        t = difference([F, -F], a, a, b, slack=30.0)
        np.testing.assert_allclose(t.minimum, 3 * np.cos(np.pi / 6) - 2)
        np.testing.assert_allclose(t.across, [[3.0, -3.0]])
        np.testing.assert_allclose(difference([F], a, a, b, slack=40.0).minimum, 0.0)
        H = np.eye(3)
        self.assertTrue(np.isnan(difference([H], a, a, b).minimum[0]))
        with self.assertRaises(ValueError):
            difference([F], a, a, b, slack=-1.0)
        with self.assertRaises(ValueError):
            difference([F * 0], a, a, b)

    def test_extent_checks_center_edges_and_extrapolation(self):
        v = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        r = support(v, np.array([3.0, 5.0]))
        self.assertEqual(r["quadrants"], 4)
        self.assertAlmostEqual(r["edge"], -3.0)
        self.assertAlmostEqual(support(v, [10.0, 8.0])["edge"], 0.0)
        self.assertAlmostEqual(support(v, [13.0, -4.0])["edge"], 5.0)
        self.assertIsNone(support(v[:2], [5.0, 5.0])["edge"])
