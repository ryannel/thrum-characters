"""Anatomical registration, motion and pressure tests without a subject cache."""

import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("proof/100-cast", "proof/83-body", "proof/98-sculpt", "pipeline")
]

from scipy.spatial.distance import pdist
from harness.arch_form import ArchFit, crown_span
from harness.occlusal_slide import bell, jaw, choose_arc
from harness.lip_support import quadrature, columns


class Anatomy(unittest.TestCase):
    def setUp(self):
        self.fit = ArchFit((1.0, 4.0, 5.0), 6.0, 1.1, 1.05, -5.0)
        self.p = np.random.default_rng(411).normal(size=(30, 3))

    def test_form_once(self):
        pivot = np.array(self.fit.origin)
        x = self.p + pivot
        altered = x + self.fit.change(x)
        np.testing.assert_allclose(self.fit.change(x[::-1])[::-1], altered - x)
        np.testing.assert_allclose(self.fit.change(pivot[None])[0], [0.0, 0.0, 6.0])
        with self.assertRaises(ValueError):
            self.fit.change(x[:, :2])

    def test_jaw_rigid(self):
        x = self.p + self.fit.change(self.p)
        for t in (0.0, 0.03, 0.65, 1.0):
            r = jaw(
                x,
                t,
                np.array([1.0, 0.0, 0.0]),
                0.445,
                np.array([2.0, 1.0, 0.0]),
                np.array([0.1, -0.23, 0.1]),
            )
            np.testing.assert_allclose(pdist(r), pdist(x), rtol=1.0e-10)
            if t == 0:
                np.testing.assert_allclose(r, x)

    def test_transient_contact(self):
        self.assertEqual(bell(0.0), 0.0)
        self.assertEqual(bell(1.0), 0.0)
        self.assertAlmostEqual(bell(0.5), 1.0)
        with self.assertRaises(ValueError):
            bell(1.1)

        def feasible(x, g):
            return abs(x - 0.48) > 0.17 or g > 0.011

        a, ts = choose_arc(feasible)
        self.assertTrue(len(ts) > 1)
        for t in np.linspace(0, 1, 25):
            self.assertTrue(feasible(t, a * bell(t)))
        self.assertEqual(choose_arc(lambda t, u: True), (0.0, []))
        with self.assertRaises(ValueError):
            choose_arc(lambda t, u: False)
        with self.assertRaises(ValueError):
            choose_arc(lambda t, u: t in [0.0, 1.0])

    def test_photometric_valleys(self):
        photo = np.full((220, 390, 3), [218, 204, 182], np.uint8)
        center = np.array([191.0, 112.0])
        warp = np.eye(2, 3)
        self.assertIsNone(crown_span(photo, warp, center, 0.1, 1.0))
        for x in (191 - 83, 191, 191 + 84):
            photo[:, x - 1 : x + 2] = [76, 51, 30]
        obs = crown_span(photo, warp, center, 0.1, 1.0)
        self.assertIsNotNone(obs)
        self.assertAlmostEqual(obs["width"], 8.35, delta=0.1)
        photo[:] = [211, 94, 83]
        self.assertIsNone(crown_span(photo, warp, center, 0.1, 1.0))

    def test_quadrature(self):
        p = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        t = np.array([[0, 1, 2]])
        A = quadrature(p, t, 0.28)
        self.assertGreater(A.shape[0], 20)
        np.testing.assert_allclose(A @ np.ones(len(p)), 1.0)
        np.testing.assert_allclose((A @ p).mean(0), p.mean(0))
        v = p.copy()
        v[:, 2] = 2.0
        z = columns(
            np.zeros(3),
            np.array([[0.26, 0.31, 1.0], [0.26, 0.31, 4.0], [5, 18, 0.0]]),
            t,
            v,
            0.05,
        )
        np.testing.assert_allclose(z[:2], [1.0, -2.0])
        self.assertLess(z[-1], -100.0)
