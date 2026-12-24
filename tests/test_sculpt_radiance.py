"""Synthetic, redistributable fixtures for shading, support and fold registration."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import unit
from harness.radiance import Shade, LightRelief, basis, derivative, fit_light
from harness.ribbons import contours, stitch
from harness.traces import Trace
from hinges import transverse_profile
from navel import estimate
from lighting_check import eval_fit


class Photometry(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((17, 21))
        self.v = np.c_[x.ravel() * 0.002, y.ravel() * 0.002, np.zeros(x.size)]
        i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        self.q = np.stack([i, i + 1, i + 22, i + 21], axis=1)
        self.model = LightRelief(self.v, self.q)
        self.ones = np.ones(x.size)

    def test_derivative_and_outliers(self):
        gen = np.random.default_rng(42)
        n = unit(gen.standard_normal((4000, 3)))
        c = gen.standard_normal(9) * 0.1
        c[-1] = 4.6
        eps = 1.0e-6
        for j, axis in enumerate(np.eye(3)):
            observed = (basis(n + eps * axis) @ c - basis(n - eps * axis) @ c) / 2 / eps
            np.testing.assert_allclose(observed, derivative(n, c)[:, j], atol=1.0e-8)
        y = basis(n) @ c
        damaged = y.copy()
        damaged[::13] += 2.0
        damaged[1::23] = np.nan
        fit, error = fit_light(n, damaged, np.ones(len(y)))
        self.assertLess(error, 0.004)
        self.assertLess(np.median(abs(y - basis(n) @ fit)), 0.004)
        with self.assertRaises(ValueError):
            fit_light(n, y, np.zeros(len(y)))

    def test_gradient_and_cavity(self):
        offset = self.v @ np.array([0.032, -0.064, 0])
        direction = np.tile([3.0, 1.0, 0.51], (len(offset), 1))
        M = self.model.operator(direction, 51)
        np.testing.assert_allclose(M @ offset, 51 * offset - 0.032, atol=1.0e-7)
        np.testing.assert_allclose(M @ self.ones, 51.0, atol=1.0e-7)

    def field(self, err=0.04, gain=1.0):
        return Shade(
            np.tile([gain, 0.0, 0.0], (len(self.v), 1)), err * self.ones, self.ones
        )

    def test_angular_support(self):
        m = self.model
        a = self.field()
        np.testing.assert_array_equal(m.consensus([a], 0.0, 1.0)[0].confidence, 0.0)
        np.testing.assert_array_equal(m.consensus([a], 0.0, 0.0)[0].confidence, 1.0)
        for e, g, w in (
            (0.04, 1.0, 1.0),
            (0.04, -1.0, 0.0),
            (-0.04, -1.0, 1.0),
            (-0.04, 1.0, 0.0),
        ):
            b = self.field(e, g)
            np.testing.assert_allclose(
                m.consensus([a, b], 0.0, 1.0)[0].confidence, w, atol=0.001
            )
        with self.assertRaises(ValueError):
            m.consensus([a], 1.0, 1.1)

    def test_height_bound_and_support(self):
        m = self.model
        a = self.field(1.0, 0.0)
        m.add(a, 40.0)
        free = self.ones.copy()
        free[self.v[:, 0] < 0.006] = 0.0
        motion = m.solve(free, cap=0.00023)
        np.testing.assert_array_equal(motion[free == 0], 0.0)
        self.assertLessEqual(np.abs(motion).max(), 0.00023)
        self.assertGreater(motion[:, 2].max(), 0.00021)
        with self.assertRaises(ValueError):
            m.add(self.field(np.nan), 0.0)

    def test_held_camera_cannot_influence_solve(self):
        obs = {str(i): self.field(0.02 + i * 0.01, 0.0) for i in range(3)}
        m = self.model

        def predict():
            result = eval_fit(
                m, {"area": self.ones > 0}, self.ones, obs, 49.0, 0.84, {}
            )
            self.assertEqual(len(result), 3)
            return m.rhs.copy()

        a = predict()
        obs["2"] = self.field(-0.8, 1.0)
        np.testing.assert_array_equal(predict(), a)
        obs["1"] = self.field(-0.07, 0.0)
        self.assertGreater(np.linalg.norm(predict() - a), 1.0e-6)


class ObservedLines(unittest.TestCase):
    def test_arc_and_veto(self):
        y, x = np.indices((160, 224))
        path = 79.0 + 3 * np.cos(x * 0.033)
        mark = np.exp(-0.5 * ((y - path) / 1.82) ** 2)
        rgb = (184.0 - mark[:, :, None] * np.ones(3) * 36.0).astype("u1")
        keep = np.ones_like(y, bool)
        found = contours(rgb, keep, 0.2)
        self.assertTrue(found)
        trace = found[0][0]
        self.assertGreater(np.ptp(trace.xy[:, 0]), 30.0)
        self.assertLess(
            np.max(abs(trace.xy[:, 1] - 79.0 - 3 * np.cos(trace.xy[:, 0] * 0.033))), 1.2
        )
        keep[68:90] = False
        self.assertFalse(contours(rgb, keep, 0.2))
        with self.assertRaises(ValueError):
            contours(rgb, keep, -0.1)

    def test_bridge_only_parallel_fragments(self):
        def frag(x0, y):
            x = x0 + np.arange(31)
            return Trace(np.c_[x, x * 0 + y], np.full(len(x), 0.019)), 0.4

        smooth = stitch([frag(0, 0), frag(39, 0)], 0.2, 9.0, 0.007)
        self.assertEqual(len(smooth), 1)
        self.assertFalse(stitch([frag(0, 0), frag(39, 9)], 0.2, 9.0, 0.007))

    def test_soft_profile(self):
        d = np.array([0.0, 0.0, 3.0, -3.0, 0.0])
        t = np.array([0.0, 0.5, 0.5, 0.5, 1.0])
        h = transverse_profile(d, t, 0.02, 0.4)
        self.assertEqual(h[0], 0.0)
        self.assertEqual(h[-1], 0.0)
        self.assertLess(h[1], 0.0)
        self.assertGreater(h[2], 0.0)
        self.assertEqual(h[3], h[2])

    def test_anchored_arch(self):
        y, x = (np.indices((320, 320)) - 160) * 0.2
        intensity = 180.0 - 130.0 * np.exp(
            -0.5 * ((y - (2.0 + 0.035 * x**2)) / 0.78) ** 2
        ) * np.exp(-((x / 7.2) ** 8))
        rgb = np.repeat(intensity[:, :, None], 3, axis=2).astype("u1")
        p = estimate(rgb, 0.2)
        self.assertLess(abs(p["centre"][1] - 170.0), 2.1)
        self.assertLess(abs(p["curve"] / p["radius"] ** 2 - 0.035), 0.009)
        with self.assertRaises(ValueError):
            estimate(np.full_like(rgb, 160), 0.2)


if __name__ == "__main__":
    unittest.main()
