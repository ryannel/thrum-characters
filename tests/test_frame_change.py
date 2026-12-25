from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.frame_change import Alignment
from harness.stage import Lens


class ChangeFrame(unittest.TestCase):
    def setUp(self):
        self.v = np.random.default_rng(92).normal([11, 1500, 100], 30, (37, 3))
        self.c = Lens(
            np.array([2048, 2560]),
            Rotation.from_rotvec([0.2, 0.9, -0.3]).as_matrix(),
            np.array([3, 1470, 180]),
            7.0,
            np.array([650, 888]),
            0.0009,
        )

    def test_incoming_frame_arbitrary(self):
        r = Rotation.from_rotvec([0.03, -0.21, 0.041]).as_matrix()
        h = Alignment(r, np.array([1.0, 48.0, -9.0]), 1.2)
        w = h.apply(self.v)
        d = h.change(self.c)
        fitted = Alignment.match(w[:23], self.v[:23])
        np.testing.assert_allclose(fitted.apply(w), self.v, atol=1.0e-10)
        self.assertAlmostEqual(fitted.scale, 1.0 / 1.2)
        np.testing.assert_allclose(
            fitted.change(d).project(self.v), self.c.project(self.v), atol=1.0e-10
        )
        self.assertLess(h.verify(self.c, self.v), 1.0e-8)
        self.assertLess(fitted.verify(d, w), 1.0e-8)

    def test_holdout_motion_survives(self):
        v = self.v.copy()
        v[-3:] += np.array([2.0, -3.0, 5.0])
        h = Alignment.match(v[:-3], self.v[:-3])
        np.testing.assert_allclose(
            h.apply(v)[-1] - self.v[-1], [2.0, -3.0, 5.0], atol=1.0e-9
        )
        c = self.c
        bad = Alignment(2.0 * np.eye(3), np.zeros(3), 1.0)
        with self.assertRaises(ValueError):
            bad.verify(c, v)

    def test_reject_collapse_and_reflection(self):
        for v in (self.v * [1, 1, 0], self.v * [-1, 1, 1], self.v * np.nan, self.v[:2]):
            with self.assertRaises(ValueError):
                Alignment.match(v, self.v[: len(v)])
