"""Source-only checks for layer assignment under fixed cameras."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.camera import Camera
from depth.section import Sensor
from ray_support import polygon, cone, interval, inside
from layer_audit import classify, agreement


class TestBounds(unittest.TestCase):
    def setUp(self):
        self.front = Camera(np.eye(3), 1.0, [4.0, 4.0, 0.0])
        self.side = Camera(
            Rotation.from_euler("y", 90, degrees=True).as_matrix(), 1.0, [4.0, 4.0, 0.0]
        )
        self.mask = np.ones((9, 9), bool)

    def test_parallel(self):
        lo, hi = interval(
            self.front, np.array([[4, 4], [12, 4], [4, 9]]), cone(self.side, self.mask)
        )
        np.testing.assert_allclose(lo[:2], [-4.5] * 2, atol=1.0e-6)
        np.testing.assert_allclose(hi[:2], [4.5] * 2, atol=1.0e-6)
        self.assertGreater(lo[2], hi[2])
        # A second, non-coincident silhouette disambiguates x.
        planes = np.vstack([cone(self.front, self.mask), cone(self.side, self.mask)])
        lo, hi = interval(self.front, [[4, 4], [12, 4], [4, 9]], planes)
        self.assertEqual((lo <= hi).tolist(), [True, False, False])
        bound = cone(self.front, self.mask, padding=0.5)
        lo, hi = interval(self.front, [[4, 9]], bound)
        self.assertLessEqual(lo[0], hi[0])

    def test_finite_camera_and_oblique(self):
        # Rotated, anisotropic cameras. Centre, principal point and origin differ.
        for units in [0.1, 1.0, 4.0]:
            tgt = Sensor(
                Rotation.from_euler("xyz", [12, -31, 17], degrees=True).as_matrix(),
                2 / units,
                [9.0, 4.0, 3.0 * units],
                [7.0, 5.0],
                0.018 / units,
                1.3,
            )
            src = Sensor(
                Rotation.from_euler("xyz", [-12, 41, 20], degrees=True).as_matrix(),
                1.22 / units,
                [6.0, 3.0, 1.0 * units],
                [5.0, 6.0],
                0.021 / units,
                0.8,
            )
            rng = np.random.default_rng(77)
            q = rng.uniform(-7.0, 7.0, (4500, 3)) * units
            measured = inside(tgt, self.mask, q)
            pix = src.project(q)
            lo, hi = interval(src, pix[:, :2], cone(tgt, self.mask))
            np.testing.assert_array_equal(
                (lo <= pix[:, 2]) & (pix[:, 2] <= hi), measured
            )
            self.assertTrue(measured.any() and (~measured).any())
            # Lines at and behind the pinhole are not a second subject.
            behind = tgt.unproject(np.array([[4.0, 4.0, 100.0 * units]]))
            self.assertFalse(inside(tgt, self.mask, behind).any())

    def test_hole_is_a_relaxation(self):
        self.mask[4, 4] = False
        lo, hi = interval(self.front, [[4, 4]], cone(self.front, self.mask))
        self.assertTrue(lo[0] < 0.0 < hi[0])
        self.assertFalse(inside(self.front, self.mask, np.zeros((1, 3)))[0])

    def test_single_pixel_and_invalid(self):
        mask = np.zeros((3, 3), bool)
        mask[0, 2] = True
        self.assertEqual(len(polygon(mask)), 4)
        with self.assertRaises(ValueError):
            polygon(~self.mask)
        with self.assertRaises(ValueError):
            interval(self.front, np.ones((4, 3)), cone(self.front, self.mask))


class TestDiscontinuity(unittest.TestCase):
    def test_invalid_and_spikes(self):
        for size in (48, 750):
            m = np.ones((50, 200), bool)
            z = np.zeros(m.shape)
            z[:, 5] = -1200
            far, _, _ = classify(m, m, z, size, 62.5)
            self.assertFalse(far.any(), "A single bad code created a second surface")
            z[:, :14] = -60
            valid = m.copy()
            valid[:, 13:15] = False
            far, _, _ = classify(m, valid, z, size, 62.5)
            self.assertFalse(far.any(), "Crossed an unobserved boundary")

    def test_accounting(self):
        m = np.ones((45, 80), bool)
        z = np.zeros(m.shape)
        z[:, :9] = -30
        far, half, near = classify(m, m, z, 70.0, 62.5)
        self.assertEqual(far.sum(), 9 * 45)
        hit = m.copy()
        hit[0, :] = False
        z[1, :] = 0
        data = agreement(z, hit, far, half, near)
        self.assertEqual(
            [data[k] for k in ("missing", "wrongLayer", "behind")], [9, 9, 43 * 9]
        )
