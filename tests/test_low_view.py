"""An expression conflict can withhold authority without masking the scoreboard."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "proof/80-surface"), str(ROOT / "pipeline")]
from low_view import Guard, calibration_data, check_first_hits
from depth.camera import Camera


class LowViewTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.eye(3), 2., np.array([63., 56., 4.]))
        theta = np.arange(16) * np.pi / 8
        ellipse = np.c_[4.*np.cos(theta), 2.*np.sin(theta), np.zeros_like(theta)]
        points = np.stack([ellipse + [-12., 0, 0], ellipse + [12., 0, 0]])
        low = self.camera.project(points)[..., :2]
        low[:, :, 1] = 62.
        self.guard = Guard(points, low)
        self.domain = np.ones((120, 120), bool)

    def test_both_exposures_covered_and_outlier_rejected(self):
        m = self.guard.protected(self.camera, self.domain.shape)
        for x in (39, 87):
            self.assertTrue(m[52:63, x].all())
        self.assertFalse(m[90].any())
        self.assertFalse(m[:, 63].any())
        wrong = Guard(self.guard.xyz, self.guard.low + [10., 36.])
        prior = Guard(self.guard.xyz, None)
        np.testing.assert_array_equal(wrong.protected(self.camera, m.shape),
                                      prior.protected(self.camera, m.shape))

    def test_changing_lids_cannot_change_camera_inputs(self):
        m = self.guard.protected(self.camera, self.domain.shape)
        values = np.random.default_rng(42).standard_normal((*m.shape, 4)).astype("f")
        bad = values.copy()
        bad[m] = -1.e3
        a, b = [calibration_data(self.domain, v[..., 0], v[..., 1:], m) for v in (values, bad)]
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a[0][~m], values[~m, 0])
        self.assertTrue(self.domain.all())

    def test_visible_triangle_inside_protected_area_rejected(self):
        f = self.camera
        m = self.guard.protected(f, self.domain.shape)
        q = np.float32([[10, 10, 0], [100, 10, 0], [10, 100, 0]])
        t = np.uint32([[0, 2, 1]])
        mesh = (q, t, None)
        report = check_first_hits(f, f, mesh, mesh, self.domain, m)
        self.assertEqual(report["silhouettePixels"], self.domain.size)
        changed = (np.vstack([q, q + [0, 0, 1]]).astype("f"), np.vstack([t, t + 3]), None)
        with self.assertRaisesRegex(ValueError, "eyelid"):
            check_first_hits(f, f, mesh, changed, self.domain, m)


if __name__ == "__main__":
    unittest.main()
