"""Known shape and collision interventions for the multiview tongue fit."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.articulator import Blade, search
from harness.lingual_volume import volume
from harness.lingual_shape import TonguePose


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


class MobileBlade(unittest.TestCase):
    def setUp(self):
        p, t = tongue()
        g = np.c_[p[:, 0] * 0, np.exp(-np.square(p[:, 0] / 4)), p[:, 2] * 0]
        self.p = p
        self.t = t
        self.g = g
        self.w = np.array([0.5, 0.9, -1.0, -0.3, 1.0, 0.4, 0.15, -0.6, 0.01, 0.3])
        self.b = TonguePose(p, p, p, t, g)

    def test_conserves_both_poses_and_fixes_root(self):
        q = self.b.fit(self.w)
        half = 0.5 * (self.p + q) + self.b.between(self.p, q - self.p)
        for a in (q, half):
            self.assertAlmostEqual(volume(a, self.t), volume(self.p, self.t), places=7)
            np.testing.assert_array_equal(a[:3], self.p[:3])
        self.assertGreater(np.max(abs(q - self.p)), 0.5)

    def test_scale_and_translation(self):
        expected = self.b.fit(self.w)
        for s in (0.84, 1.2):
            shift = [8.0, 1389.0, 33.0]
            a = self.p * s + shift
            b = TonguePose(a, a, a, self.t, self.g * s)
            np.testing.assert_allclose(b.fit(self.w), expected * s + shift, atol=1.0e-8)

    def test_bad_geometry_or_weight(self):
        for a in (self.w[:8], self.w * 100, self.w * np.nan):
            with self.assertRaises(ValueError):
                self.b.fit(a)
        for q in (self.p * 0.2, self.p * np.nan, self.p[:-1]):
            with self.assertRaises(ValueError):
                TonguePose(self.p, q, self.p, self.t, self.g)
        with self.assertRaises(ValueError):
            TonguePose(self.p, self.p, self.p, self.t[::-1, ::-1], self.g)
