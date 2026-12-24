"""Known synthetic geometry tests for the separate, reusable portrait camera."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "proof/100-cast"))
from harness.portrait import calibration, frame, pupil_scale, bounded_frame
from harness.orbit import project
from harness.cranial import landmarks
from harness.space import base, BODY, lay_flat


class PortraitLens(unittest.TestCase):
    def test_profile_pan_and_oversize(self):
        # A registered image may have space beyond the cropped landmark frame.
        args = (
            np.array([500, 600]),
            np.array([130, 105, 630, 705]),
            [500, 600],
            [810, 750],
        )
        xy, s = bounded_frame([380, 199], 0.38, *args)
        np.testing.assert_array_equal(xy, [380, 199])
        self.assertEqual(s, 0.38)
        for k in (0.9, 2.1):
            xy, s = bounded_frame([640, -220], k, *args)
            low = xy + 0.5 - np.array(args[0]) * s * 0.5 + [130, 105]
            high = low + np.array(args[0]) * s
            self.assertTrue((low > 0).all() and (high < args[-1]).all())
            self.assertEqual(s < k, k > 1)
        with self.assertRaises(ValueError):
            bounded_frame([1, 1], -1, *args)

    def fixture(self):
        v = lay_flat(base(), 1.72)[:BODY]
        h = 2.0 * v[133, 1]
        cam = np.array([0.002, 0.058, 0.918, 0.0, 0.0, 0.0, 0.58])
        pitch = 0.00041
        c = np.array([383.5, 479.5])
        xy, z = project(v[None], cam[None], h)
        record = dict(cam=cam.tolist(), height=h, centre=c.tolist(), pitch=pitch)
        tags = landmarks()
        a, b = tags[:, :2].astype(int).T
        points = np.zeros((478, 3))
        points[b, :2] = xy[0, a] / [pitch, -pitch] + c
        ipd = 0.063
        factor = cam[2] / (1 - z[0, 133] * cam[6])
        points[[468, 473], :2] = np.array(
            [[-0.5, 0], [0.5, 0]]
        ) * ipd / pitch * factor + [384, 315]
        fg = np.zeros((960, 768), bool)
        fg[35:870, 140:625] = True
        w = dict(
            points=points,
            rgb=np.zeros((960, 768, 3), "u1"),
            foreground=fg,
            z=fg.astype("f"),
            normal=np.dstack([fg * 0.0, fg * 0.0, fg * 1.0]),
        )
        return v, w, record, ipd

    def test_pupil_units_and_projection_round_trip(self):
        v, w, record, ipd = self.fixture()
        f = frame("front", record, w, v[133])
        self.assertAlmostEqual(ipd, pupil_scale(f.sensor, w["points"], v))
        a, b = landmarks()[:, :2].astype(int).T
        np.testing.assert_allclose(f.raw(v[a])[:, :2], w["points"][b, :2], atol=1.0e-6)
        c = calibration("front", v, w, ipd)
        f = frame("front", c, w, v[133])
        mm = (
            np.linalg.norm(f.raw(v[a])[:, :2] - w["points"][b, :2], axis=1)
            * c["pitch"]
            * 1000
        )
        self.assertLess(float(np.median(mm)), 1.0)

    def test_invalid_span_and_bad_depth(self):
        v, w, record, ipd = self.fixture()
        with self.assertRaises(ValueError):
            calibration("front", v, w, 0.4)
        w["z"][:] = np.nan
        with self.assertRaises(ValueError):
            frame("front", record, w, v[133])

    def test_alias_guard(self):
        from take100 import PORTRAITS, portrait_index

        roles = {k: "same" for k in PORTRAITS}
        with patch(
            "take100.observation", return_value=({"source": {"image.png": "same"}}, {})
        ):
            with self.assertRaisesRegex(ValueError, "unique"):
                portrait_index(roles)
