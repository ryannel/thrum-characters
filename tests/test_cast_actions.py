"""Motion estimates, contact-preserving fields and iris-independent jaw cues."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.acting_sculpt import project_patch, smooth_points
from harness.performance import bounded, fraction
from harness.incisors import observe
from harness.elastic import all_halves, limit_operator
from harness.expression_depth import carry, linear_fit, relative, Sensor
from harness.expression_lines import consensus
from harness.surface import ratio


class Response(unittest.TestCase):
    def test_fraction(self):
        points = np.array([[0.0, 0.0], [3.0, 4.0], [4.0, 4.0]])
        np.testing.assert_allclose(fraction(points), [0.0, 5.0 / 6, 1.0])
        with self.assertRaises(ValueError):
            fraction(points * 0.0)

    def test_target_outliers_and_box(self):
        A = np.tile(np.eye(2), (30, 1, 1))
        b = np.tile([0.54, 1.4], (30, 1))
        b[4] = [100.0, -40.0]
        names = ["smile", "jaw"]
        result = bounded(A, b, np.ones(30), names, np.zeros(2), regular=0.1, huber=0.4)
        self.assertAlmostEqual(result[0], 0.54, delta=0.025)
        self.assertAlmostEqual(result[1], 1.0)
        with self.assertRaises(ValueError):
            bounded(A, b, np.ones(30), ["a", "a"], np.zeros(2))

    def test_symmetric_penalty(self):
        A = np.eye(2)[None]
        b = np.array([[0.25, 0.84]])
        result = bounded(
            A, b, np.ones(1), ["upLeft", "upRight"], np.zeros(2), regular=0.1, pairs=5.0
        )
        self.assertLess(np.ptp(result), 0.02)
        self.assertAlmostEqual(result.mean(), b.mean(), delta=0.008)

    def test_open_bite(self):
        src = np.zeros((600, 400, 3), "u1")
        pts = np.full((478, 2), 182.0)
        pts[13, 1] = 153.0
        pts[14, 1] = 291.0
        src[162:196, :, :] = [212, 182, 135]
        src[250:290, :, :] = [207, 160, 119]
        t = observe(src, np.eye(2, 3), pts, np.zeros_like(pts), 0.2)
        self.assertAlmostEqual(t["upper"]["mm"], -5.3, delta=0.3)
        self.assertAlmostEqual(t["lower"]["mm"], 5.5, delta=0.3)
        pts[14] = pts[13]
        self.assertNotIn(
            "upper", observe(src, np.eye(2, 3), pts, np.zeros_like(pts), 0.2)
        )

    def test_close_bite_prior(self):
        src = np.zeros((576, 400, 3), "u1")
        pts = np.full((478, 2), 200.0)
        pts[13, 1] = 172.0
        pts[14, 1] = 223.0
        src[177:215, :, :] = [188, 174, 157]
        t = observe(src, np.eye(2, 3), pts, np.zeros_like(pts), 0.2)
        self.assertTrue(t["close"])
        self.assertNotIn("lower", t)

    def test_depth_calibration(self):
        z = np.linspace(-10.0, 10.0, 40)
        values = np.column_stack([0.5 - 0.001 * z, 0.7 - 0.002 * z])
        target = 0.71 * values + 0.06
        target[:4] -= 0.002
        support = np.ones(len(z))
        support[:4] = 0
        y, w, stats = relative(
            Sensor(None, values, np.ones(40)),
            Sensor(None, target, np.ones(40)),
            z,
            support,
        )
        np.testing.assert_allclose(y[4:], 0, atol=1.0e-6)
        self.assertTrue((y[:4] > 1.0).all())
        self.assertEqual(len(stats), 2)
        with self.assertRaises(ValueError):
            linear_fit(z, z, support * 0)

    def test_carry(self):
        v = np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 31.0]]
        )
        dz = carry(
            v, np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), 4.0
        )
        self.assertGreater(dz[1], 0.5)
        self.assertEqual(dz[3], 0.0)

    def test_inactive_material(self):
        base = np.ones((4, 50, 50), "f") * 0.18
        base[1, 10:40, 10:40] = 0
        base[2, 10:40, 10:40] = 0
        fixed = consensus(base, 0.2, 0.96)
        self.assertLess(fixed[0, 2, 2], 0.013)
        self.assertGreater(fixed[0, 25, 25], 0.16)

    def test_no_missing_motion(self):
        p = np.eye(3)
        a = smooth_points(p, p * 0, np.ones(3), p)
        np.testing.assert_allclose(a, 0.0)
        with self.assertRaises(ValueError):
            smooth_points(p, p, np.ones(3), p, radius=-1.0)

    def test_project_both_diagonals(self):
        v = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ]
        )
        q = np.array(
            [
                [0, 1, 2, 3],
                [4, 7, 6, 5],
                [0, 4, 5, 1],
                [1, 5, 6, 2],
                [2, 6, 7, 3],
                [3, 7, 4, 0],
            ]
        )
        f = all_halves(q)
        L = limit_operator(q, len(v))
        proposal = np.zeros_like(v)
        proposal[2] = [-0.8, -0.4, 0.15]
        self.assertLess(ratio(v, v + proposal, f).min(), 0.01)
        move = project_patch(v, q, proposal)
        self.assertGreater(ratio(v, v + move, f).min(), 0.5)
        self.assertGreater(ratio(L @ v, L @ (v + move), f).min(), 0.5)
        self.assertGreater(np.linalg.norm(move), 0.2)


if __name__ == "__main__":
    unittest.main()
