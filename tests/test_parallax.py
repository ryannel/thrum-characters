"""Known shifts along and across rectified rays."""

import unittest
from types import SimpleNamespace
import sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.plane import Plane
from inspection.parallax import depth_test, epipolar, at, reproject


class TestStereo(unittest.TestCase):
    def setUp(self):
        size = 128
        center = np.full(2, (size - 1) / 2)
        self.front = Lens(
            np.array([size, size]), np.eye(3), np.zeros(3), 4.0, center, 0.0
        )
        c, s = np.cos(0.6), np.sin(0.6)
        self.side = Lens(
            np.array([size, size]),
            np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            np.zeros(3),
            4.0,
            center,
            0.0,
        )
        self.plane = Plane(center, 0.25, (size, size), 0.25)
        uv = self.plane.pixels()
        self.xyz = self.front.back(np.dstack((uv, np.zeros((size, size)))))
        self.mask = np.ones((size, size), bool)
        self.zone = np.all(np.abs(uv - center) < 45, 2)
        self.data = cv2.GaussianBlur(
            np.random.default_rng(42).normal(size=(size, size)).astype("f"),
            (0, 0),
            1.25,
        )

    def score(self, dx=0, dy=0):
        image = np.roll(self.data, (-dy, -dx), axis=(0, 1))
        return depth_test(
            image,
            self.data,
            self.mask,
            self.zone,
            self.front,
            self.side,
            self.plane,
            self.xyz,
        )

    def test_horizontal_shift_explained_by_depth(self):
        self.assertEqual(self.score()["status"], "consistent")
        a = self.score(7, 0)
        self.assertEqual(a["status"], "depth_possible")
        self.assertAlmostEqual(a["cross_mm"], 0.0)
        self.assertGreater(a["depth"], 0.98)

    def test_transverse_mismatch_and_absent_support(self):
        a = self.score(1, -8)
        self.assertEqual(a["status"], "transverse")
        self.assertAlmostEqual(a["cross_mm"], 2.0)
        self.assertGreater(a["free"] - a["depth"], 0.65)
        self.zone[:] = False
        self.assertEqual(self.score()["status"], "insufficient")

    def test_true_landmarks_and_range_ambiguity(self):
        p = self.xyz[20:40, 60].copy()
        p[:, 2] = np.linspace(-2, 3, len(p))
        a, b = [cam.project(p)[:, :2] for cam in [self.front, self.side]]

        def err(change):
            return epipolar(self.plane, self.front, self.side, a, b + change)

        np.testing.assert_allclose(err([50, 0]), 0, atol=1.0e-8)
        np.testing.assert_allclose(abs(err([1, 4])), 1.0, atol=1.0e-8)
        self.assertTrue(
            np.isnan(epipolar(self.plane, self.front, self.front, a, b)).all()
        )

    def test_no_hidden_registration(self):
        self.xyz[:, :, 0] += 0.35
        with self.assertRaises(ValueError):
            self.score(5, 1)

    def test_reprojection_respects_tilt_occlusion_and_visibility(self):
        v = np.ones_like(self.data)
        n = np.zeros(self.xyz.shape, "f")
        n[:, :, 2] = 1.0
        # Rotating the view of a flat plane leaves the unprojected normals unchanged.
        side = n @ self.side.R.T
        a = SimpleNamespace(normal=n, valid=v > 0, depth=self.data * 0.0, part=v)
        depth = -self.xyz[:, :, 0] * np.tan(0.6)
        b = SimpleNamespace(normal=side, valid=v > 0, depth=depth, part=v.copy())
        xyz, ok, na, nb, pull = reproject(
            self.plane, self.plane, self.front, self.side, a, b, [a, a], [b, b]
        )
        self.assertGreater(ok.sum(), self.data.size * 0.9)
        np.testing.assert_allclose(na[ok], nb[ok], atol=1.0e-6)
        np.testing.assert_allclose(xyz[ok], self.xyz[ok])
        b.part[:] = 3
        self.assertFalse(
            reproject(
                self.plane, self.plane, self.front, self.side, a, b, [a, a], [b, b]
            )[1].any()
        )
        b.part[:] = 1
        b.depth += 3.0
        self.assertFalse(
            reproject(
                self.plane, self.plane, self.front, self.side, a, b, [a, a], [b, b]
            )[1].any()
        )

    def test_large_grids_and_no_rays(self):
        x = np.tile(np.array([[12.0, 41.0]]), (57000, 1))
        np.testing.assert_allclose(at(self.data, x), self.data[41, 12])
        self.assertEqual(len(at(self.data, x[:0])), 0)
