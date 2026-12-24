"""Known shape and collision interventions for the multiview tongue fit."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.articulator import Blade, search
from harness.lingual_volume import volume


def tongue():
    theta = np.arange(128) * (np.pi * (3 - np.sqrt(5)))
    z = np.linspace(-1, 1, len(theta))
    radius = np.sqrt(1 - z * z)
    v = np.c_[radius * np.cos(theta), radius * np.sin(theta), z] * [14.0, 7.0, 31.0] + [
        0.0,
        -4.0,
        -53.0,
    ]
    hull = ConvexHull(v)
    t = hull.simplices.copy()
    a, b, c = v[t].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * hull.equations[:, :3], axis=1) < 0
    t[flip] = t[flip, ::-1]
    return v, t


class Camera:
    def __init__(self, pos, dim):
        self.target = pos[:, dim].max()
        self.dim = dim

    def score(self, pos):
        d = (pos[:, self.dim].max() - self.target) / 6.0
        return np.exp(-d * d), d


class Articulation(unittest.TestCase):
    def setUp(self):
        v, t = tongue()
        self.blade = Blade(v, v, t)
        self.w = np.array([5.0, 2.0, 0.4, 0.2, 0.3, 0.0, 0.0])
        self.example = self.blade.shape(self.w)
        self.cameras = [Camera(self.example, d) for d in (1, 2)]

    def test_root_volume_and_curve(self):
        b = self.blade
        np.testing.assert_array_equal(self.example[0], b.base[0])
        between = (b.base + self.example) * 0.5
        for p in (self.example, between + b.correct(between)):
            self.assertAlmostEqual(volume(p, b.tri), b.goal, places=7)
        with self.assertRaises(ValueError):
            b.shape(self.w * 10)
        with self.assertRaises(ValueError):
            Blade(b.base, b.base, b.tri[1:])

    def test_contact_fallback_and_replay(self):
        b = self.blade

        def run(test):
            return search(b, self.cameras, test, n=36, refine=1)

        fit = run(lambda p: True)
        self.assertGreater(fit.after[:, 0].mean(), fit.before[:, 0].mean() + 0.17)
        np.testing.assert_array_equal(fit.control, run(lambda p: True).control)
        stuck = run(lambda p: np.allclose(p, b.base))
        self.assertGreater(stuck.rejected, 0)
        np.testing.assert_array_equal(stuck.shape, b.base)
        with self.assertRaises(ValueError):
            search(b, self.cameras[:1], lambda p: True)
        with self.assertRaises(ValueError):
            search(b, self.cameras, lambda p: False, n=2, refine=0)
