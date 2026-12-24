"""Synthetic tests of screen-space tracing and chart-free gradient lifting."""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.traces import Trace, track
from harness.traced_relief import neutral_profile
from harness.relieffit import gradients
from base import unit


class Constant:
    def __init__(self, n, weight=1.0):
        self.target = unit(np.array(n, float))
        self.w = weight

    def project(self, v, n, q, mid):
        return np.tile(self.target, (len(mid[0]), 1)), np.full(len(mid[0]), self.w)


class TraceField(unittest.TestCase):
    def test_isolated_dark_mark(self):
        image = np.zeros((20, 40))
        image[:, 7] = 1.0
        image[10, 12] = 1.57
        self.assertTrue(np.all(track(image) == 7))
        with self.assertRaises(ValueError):
            track(np.array([[np.nan]]))

    def test_signed_projection(self):
        line = Trace(
            np.array([[0, 0], [1, 0], [2, 0]], float), np.array([0.0, 0.5, 1.0])
        )
        chosen, d, u, w = line.locate(
            np.array([[1.25, 1.0], [0.75, -0.3], [1.0, 2.8]]), 2.0
        )
        np.testing.assert_array_equal(chosen, [0, 1])
        np.testing.assert_allclose(d, [1.0, -0.3])
        np.testing.assert_allclose(u, [0.625, 0.375])
        np.testing.assert_allclose(u, w)

    def test_taper(self):
        for label in ["lid", "under", "fold", "upper", "lower"]:
            ends = np.array([0.0, 1.0])
            np.testing.assert_allclose(neutral_profile(label, 0.0, ends, 0.75), 0.0)
            self.assertLess(abs(neutral_profile(label, 18.0, 0.44, 1.0)), 0.001)
        self.assertGreater(
            neutral_profile("lid", 2.0, 0.5, 0.87),
            neutral_profile("lid", 0.0, 0.5, 0.87),
        )

    def test_slope_and_lock(self):
        x, y = np.meshgrid(np.linspace(-0.01, 0.01, 11), np.linspace(-0.01, 0.01, 11))
        v = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        a = np.arange(len(v)).reshape(x.shape)[:-1, :-1].ravel()
        q = np.c_[a, a + 1, a + 12, a + 11]
        target = Constant([-0.13, 0, 1])
        free = np.ones(len(v))
        free[60] = 0.0
        field = gradients(v, q, [target])
        self.assertTrue(np.all(field.solve(free * 0) == 0))
        v0 = v.copy()
        delta = field.solve(free, radius=0.25, membrane=0.0, bend=0.0, limit=0.1)
        self.assertTrue(np.array_equal(v, v0))
        np.testing.assert_array_equal(delta[60], 0.0)
        np.testing.assert_allclose(delta[:, 2], 0.13 * v[:, 0], atol=0.00002)
        opposing = gradients(v, q, [target, Constant([0.13, 0, 1])])
        np.testing.assert_allclose(opposing.solve(free), 0.0, atol=1.0e-10)
        with self.assertRaises(ValueError):
            field.solve(free, radius=0)
