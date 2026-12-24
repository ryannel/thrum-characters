"""An isolated knee should transport a local correction without scaling it."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.knee import single_joint, knee, support, slide


class Hinge(unittest.TestCase):
    def setUp(self):
        self.p = np.array([80.0, 400.0, -28.0])
        self.v = self.p + np.array([[0.0, -50.0, 0.0]] * 3)
        self.w = np.array([0.0, 0.5, 1.0])
        self.j = {
            "LeftUpLeg": [self.p + [0, 400, 0]],
            "RightUpLeg": [self.p + [-160, 400, 0]],
            "LeftLeg": [self.p],
            "RightLeg": [self.p + [-160.0, 0.0, 0.0]],
        }

    def test_isolated_blend(self):
        rot = single_joint(self.v, self.p, [90, 0, 0], self.w)
        a = 50.0 / np.sqrt(2.0)
        np.testing.assert_allclose(
            rot.posed - self.p, [[0, -50, 0], [0, -a, -a], [0, 0, -50]], atol=1.0e-10
        )
        delta = np.array([[1.0, -3.0, 0.6], [0.1, 1.1, 0.2], [2.0, -3.0, 1.0]])
        transported = single_joint(
            self.v + rot.blend.inv().apply(delta), self.p, rot.vector, self.w
        )
        np.testing.assert_allclose(transported.posed, rot.posed + delta)

    def test_support_translates_and_mirrors(self):
        u = np.vstack(
            [
                self.v,
                self.v - [160.0, 0.0, 0.0],
                self.p + [0.0, 350.0, 0.0],
                self.p - [80.0, 0.0, 0.0],
            ]
        )
        a = support(u, self.j, "Left")
        np.testing.assert_allclose(a, [1, 1, 1, 0, 0, 0, 0, 0])
        b = support(u, self.j, "Right")
        self.assertEqual((a * b).max(), 0.0)
        j = {k: np.asarray(p) + 92.0 for k, p in self.j.items()}
        np.testing.assert_allclose(support(u + 92.0, j, "Left"), a)
        self.assertLess(knee(self.v, self.j, "Left", self.w).vector[-1], 0)
        self.assertGreater(knee(self.v, self.j, "Right", self.w).vector[-1], 0)

    def test_bad_swing(self):
        for v, w in (
            ([0, 0, 180], self.w),
            ([0, 0, 15], self.w + 1),
            ([0, np.nan, 0], self.w),
        ):
            with self.assertRaises(ValueError):
                single_joint(self.v, self.p, v, w)

    def test_stabilize_supported_patch_only(self):
        # A regular band with two fully pinned ends.
        a = np.arange(12) * np.pi / 6
        centre = np.array([np.cos(a) * 38.0, np.zeros(12), np.sin(a) * 38.0]).T
        v = np.vstack([centre + [0.0, y, 0.0] for y in np.linspace(-105, 105, 15)])
        q = np.array(
            [
                [
                    r * 12 + i,
                    r * 12 + (i + 1) % 12,
                    (r + 1) * 12 + (i + 1) % 12,
                    (r + 1) * 12 + i,
                ]
                for r in range(14)
                for i in range(12)
            ]
        )
        w = np.clip(0.5 - v[:, 1] / 120.0, 0, 1)
        swing = single_joint(v, np.zeros(3), [86, 0, 0], w)
        free = np.clip((90.0 - abs(v[:, 1])) / 40.0, 0, 1)
        inc, target, stats = slide(v, q, swing, free)
        np.testing.assert_allclose(inc[free == 0], 0)
        np.testing.assert_allclose(
            swing.posed + swing.blend.apply(inc), target, atol=1.0e-9
        )
        self.assertGreater(stats["max_mm"], 0.0)
        self.assertGreater(stats["minimum"], 0.4)
