"""Synthetic calibration of local portrait registration and detail priors."""

import sys
import unittest
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.microrelief import paired, correlation, supported_warp
from harness.dermis import populate, labial_chart, parameters


class Relief(unittest.TestCase):
    def test_constant_and_one_view_groove(self):
        y, x = np.mgrid[-52:52, -61:61]
        image = np.repeat(
            (174 - 18 * np.exp(-(((y - 0.14 * x) / 2.1) ** 2)))[..., None], 3, axis=-1
        ).astype("u1")
        field = np.ones_like(y, dtype=bool)
        absent = np.full_like(image, 169)
        stable, info = paired(image, image, 0.16, field, field.astype("f"))
        reject, _ = paired(image, absent, 0.16, field, field.astype("f"))
        self.assertLess(float(stable.min()), -0.01)
        self.assertGreater(float(info["energy"].max()), 0.01)
        np.testing.assert_array_equal(reject, 0)
        np.testing.assert_array_equal(paired(absent, absent, 0.16, field, field)[0], 0)
        with self.assertRaises(ValueError):
            paired(image[:-1], image, 0.16, field, field)

    def test_coarse_optical_recovery(self):
        rng = np.random.default_rng(16)
        grey = cv2.GaussianBlur(
            rng.normal(125, 155, (244, 290)).astype("f"), (0, 0), 3.0
        )
        a = grey.clip(0, 255).astype("u1")
        b = np.roll(a, (-2, 3), axis=(0, 1))
        q, c = supported_warp(a, b, 0.15)
        valid = np.zeros_like(c, dtype=bool)
        valid[46:-46, 46:-46] = True

        def quality(x):
            return correlation(a, x, valid)

        self.assertGreater(
            quality(cv2.remap(b, q, None, cv2.INTER_LINEAR)), quality(b) + 0.12
        )
        self.assertGreater(c[valid].mean(), 0.5)
        with self.assertRaises(ValueError):
            supported_warp(a, b, 0)

    def test_repeatable_finite_prior(self):
        a = np.full((99, 122, 3), 115, "u1")
        domain = np.zeros(a.shape[:2], "f")
        domain[25:-25, 20:-20] = 1.0
        points = np.zeros((478, 2))
        spec = parameters(a, points, domain, 0.16)
        h, r = populate(spec, domain, 0.16)
        z, t = populate(spec, domain, 0.16)
        self.assertEqual(h.shape, (198, 244))
        np.testing.assert_array_equal(h, z)
        self.assertEqual(r, t)
        self.assertEqual(r["anchored"], 0)
        self.assertGreater(r["links"], 0)
        self.assertTrue(np.all(np.isfinite(h)))
        self.assertGreater(float(h.std()), 0)
        self.assertLess(float(h.std()), 0.01)
        np.testing.assert_array_equal(h[:15], 0)
        with self.assertRaises(ValueError):
            parameters(a, points, np.zeros_like(a), 0.16)
        with self.assertRaises(ValueError):
            populate(spec, domain, 0.16, upsample=0)

    def test_lip_warp_keeps_wet_seam_and_mouth_end(self):
        r = np.arange(220).reshape(11, 20)
        p = np.stack([r % 20 * 4.0, r // 20 + 3.0], -1).reshape(-1, 2)
        paths = {
            s: np.array([[0, y], [80, y]])
            for s, y in (("upper", 2.0), ("seam", 7.0), ("lower", 15.0))
        }
        x = labial_chart(p, paths, [r])
        np.testing.assert_array_equal(x[r[:3]], p[r[:3]])
        np.testing.assert_array_equal(x[r[:, 11]], p[r[:, 11]])
        self.assertLess(x[r[6, 1], 1], x[r[4, 1], 1])
        self.assertTrue(np.all(abs(x - p) <= 6.0))
        with self.assertRaises(ValueError):
            labial_chart(p * 0.0, paths, [r])
