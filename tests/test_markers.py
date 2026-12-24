"""Known material travel, foreshortening, occlusion and misleading texture."""

import sys
import unittest
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.markers import View, rows, detect, pairs, compare, strain, norm
from harness.stage import Lens


def sensor(angle):
    return Lens(
        np.array([500, 420]),
        Rotation.from_euler("y", angle, degrees=True).as_matrix(),
        np.zeros(3),
        4.0,
        np.array([249.5, 209.5]),
        0.002,
    )


class CameraPair(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-24:25:4, -28:29:4]
        self.p = np.c_[x.ravel(), y.ravel(), 0.03 * (x * x + y * y).ravel()]
        self.motion = np.c_[
            0.13 * x.ravel() + 3, 0.03 * y.ravel() - 4, 6 + 0.21 * x.ravel()
        ]
        self.ids = (x.ravel() > 0).astype(int)
        self.on = np.ones(len(self.p), bool)

    def watch(self, angle, dx, mask=None):
        s = sensor(angle)
        d = (s.project(self.p + dx) - s.project(self.p))[:, :2] * 0.25
        A = rows(s, self.p, d, 0.25)
        np.testing.assert_allclose(np.einsum("ijk,ik->ij", A, dx), d, atol=1.0e-10)
        return View(self.p, A, d, self.ids, self.on if mask is None else mask)

    def test_perspective_cameras_share_a_motion_component(self):
        a, b = [self.watch(t, self.motion) for t in (0, -52)]
        q = compare(a, b)
        self.assertEqual(len(q.first), len(self.p))
        self.assertLess(q.gap.max(), 1.0e-10)
        np.testing.assert_allclose(
            q.observed[:, 0], np.sum(self.motion * q.axis, 1), atol=1.0e-10
        )
        self.assertEqual(len(compare(a, a).first), 0)
        self.assertEqual(
            len(compare(a, self.watch(64, self.motion, ~self.on)).first), 0
        )

    def test_frozen_patch_missing_motion_and_changed_support(self):
        bad = self.motion.copy()
        bad[self.ids == 1] = 0
        a = self.watch(8, self.motion)
        mask = self.p[:, 1] > -8
        b = self.watch(-54, bad, mask)
        q = compare(a, b)
        np.testing.assert_array_equal(q.first, np.flatnonzero(mask))
        np.testing.assert_array_equal(q.accepted, self.ids[mask] == 0)
        # Discard displaced neighbourhoods instead of pairing a new region.
        self.assertFalse(
            compare(
                a, View(b.points + 20, b.axes, b.travel, b.zone, b.valid)
            ).accepted.any()
        )

    def test_distance_limit_and_one_to_one(self):
        a = self.watch(4, self.motion)
        b = self.watch(46, self.motion)
        d = np.zeros_like(b.points)
        d[::2, 0] = 1.25
        q = compare(
            a, View(b.points + d, b.axes, b.travel, b.zone, b.valid), radius=1.0
        )
        np.testing.assert_array_equal(q.first, np.arange(1, len(self.p), 2))

    def test_3d_chords_and_apparent_strain(self):
        a = self.watch(13, self.motion)
        uv = self.p[:, :2]
        chords = pairs(a, 0.25, uv / 0.25)
        i, j, d = chords.T
        self.assertGreater(len(i), 40)
        self.assertTrue(np.all(self.ids[i] == self.ids[j]))
        self.assertEqual(len(np.unique(i * 2 + d)), len(i))
        np.testing.assert_allclose(strain(uv, 1.12 * uv + 3, chords), 12, atol=1.0e-9)
        p = np.c_[uv, np.zeros(len(uv))]
        q = p @ Rotation.from_euler("y", 60, degrees=True).as_matrix()
        np.testing.assert_allclose(strain(p, q, chords), 0, atol=1.0e-9)
        self.assertLess(np.median(strain(uv, q[:, :2], chords)[d == 0]), -35)
        with self.assertRaises(ValueError):
            strain(p, q, np.array([[3, 3, 1]]))


class PhotometricControls(unittest.TestCase):
    def test_texture_with_translation_change_of_light_and_stretch(self):
        rng = np.random.default_rng(42)
        y, x = np.mgrid[:256, :320].astype("f")
        texture = cv2.GaussianBlur(rng.normal(size=y.shape).astype("f"), (0, 0), 1.2)
        rgb = np.uint8(np.clip(118 + 132 * texture, 0, 255))[:, :, None].repeat(3, 2)
        m = np.float32([[1.05, 0, 3.8], [0, 0.96, -1.7]])
        live = cv2.warpAffine(rgb, m, (320, 256))
        live = np.uint8(
            np.clip(live * 0.82 + np.linspace(11.0, 42.0, 320)[None, :, None], 0, 255)
        )
        step = 0.24
        z = detect(rgb, live, step, x > 0)
        on = z.usable
        self.assertGreater(on.sum(), 150)
        target = ((z.xy @ m[:, :2].T) + m[:, 2] - z.xy) * step
        self.assertLess(np.quantile(norm(z.travel[on] - target[on]), 0.90), 0.14)
        q = detect(rgb, rgb, step, x > 0)
        self.assertGreater(q.usable.sum(), 300)
        self.assertLess(np.quantile(norm(q.travel[q.usable]), 0.99), 0.02)

    def test_missing_and_flat_are_unmeasurable(self):
        a = np.full((100, 135, 3), 131, "u1")
        with self.assertRaisesRegex(ValueError, "texture"):
            detect(a, a, 0.2, np.ones(a.shape[:2], bool))
        with self.assertRaisesRegex(ValueError, "support"):
            detect(a, a, 0.2, np.ones(a.shape[:1], bool))


if __name__ == "__main__":
    unittest.main()
