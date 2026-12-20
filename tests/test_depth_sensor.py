"""Uniform sensor calibration, including the independent vertical scale."""

import unittest
import numpy as np
from tests.test_depth_accumulate import setup
from depth.accumulate import projective, lock
from depth.overlap import slope_map
from depth.sensor_fit import Clearance, improves
from depth.section import Sensor


class SensorTests(unittest.TestCase):
    def test_pinhole_roundtrip_and_scaled_pixel_centres(self):
        for cone in (True, False):
            _, views, *_ = setup(cone=cone)
            obs = views[1][1]
            xyz = np.float64([[2.0, -3.0, 5.0], [-1.0, 1.0, -2.0], [-1.0, 5.0, 4.0]])
            for ratio in (0.8, 1.0, 1.15):
                cam = Sensor(**obs.record(), aspect=ratio)
                q = cam.project(xyz)
                back = cam.unproject(q)
                np.testing.assert_allclose(back, xyz, atol=1.0e-10)
                if ratio == 1.0:
                    np.testing.assert_allclose(q, obs.project(xyz))
                mat = projective(cam)
                qh = np.c_[xyz, np.ones(len(xyz))] @ mat.T
                qh[:, :2] /= qh[:, 3:]
                np.testing.assert_allclose(qh[:, :3], q)
                crop = cam.resample(0.5, origin=(0.25, 0.25))
                np.testing.assert_allclose(crop.project(xyz)[:, :2], 0.5 * (q[:, :2] + 0.5) - 0.75)
                np.testing.assert_allclose(Sensor(**cam.record()).unproject(q), xyz)

    def test_tangent_field_is_physical_when_focals_differ(self):
        _, views, *_ = setup(cone=True)
        for aspect in (0.85, 1.15):
            cam = Sensor(**views[1][1].record(), aspect=aspect)
            n = np.broadcast_to([0.3, 0.4, np.sqrt(0.75)], (4, 5, 3))
            z = np.ones(n.shape[:2], "f")
            dx, dy, _ = slope_map(cam, z, n)
            ref = np.array([3.0, 2.0, 1.0])
            for change in ([1.0, 0.0, dx[2, 3]], [0.0, 1.0, dy[2, 3]]):
                dr = 0.001 * np.asarray(change)
                tangent = (cam.unproject(ref + dr) - cam.unproject(ref - dr)) @ cam.R.T
                self.assertAlmostEqual(float(tangent @ n[2, 3]), 0.0, places=8)
        with self.assertRaises(ValueError):
            Sensor(**views[1][1].record(), aspect=0.0)

    def test_prior_blocks_reject_unsupported_rays_and_keep_valid_depth(self):
        base, views, cam, patch, field, _ = setup(cone=True)
        history = lock(views[0][1], base, views)
        score = Clearance(history, 1)
        pixels = np.array([[32.0, 23.0, -1.0], [0.0, 23.0, -1.0], [59.0, 60.0, -1.0]])
        value = score.query(cam, pixels, 8.0)
        self.assertGreater(value[0], 0.0)
        np.testing.assert_array_less(value[1:], 0.0)
        with self.assertRaises(ValueError):
            score.query(cam, np.ones((3, 2)), 8.0)

    def test_perturbed_camera_fit_and_exact_replay(self):
        # The same curved piece under two calibrations. Reference samples
        # and earlier mesh bytes remain unchanged throughout the search.
        from dataclasses import replace
        from raster import interp
        from base import unit
        from depth.sensor_fit import calibrate
        from depth.section import raster_camera

        prior, views, *_ = setup(cone=True)
        q, t, rgb = prior
        first, second = [x[1] for x in views]
        x, y = q[:, 0], q[:, 1]
        q[:, 2] = 2 + np.exp(-((x - 26) ** 2 + (y - 33) ** 2) / 110) * 2 + 0.04 * (x - 32)
        rgb[:, 0] = np.uint8(127.0 + 28.0 * np.sin(x / 6))
        rgb[:, 1] = np.uint8(127.0 - 14.0 * np.cos(y / 8))
        sensor = Sensor(**second.record(), aspect=0.93)
        hit, bc, z = raster_camera(sensor, sensor.project(first.unproject(q)), t, 65, 65)
        mask = hit >= 0
        n = np.zeros((*mask.shape, 3), "f")
        n[mask] = (
            unit((interp(rgb, t, hit[mask], bc[mask]) - 127.5) / [-127.5, 127.5, 127.5])
            @ first.R
            @ sensor.R.T
        )
        originals = [v.copy() for v in [*prior, mask, n, z]]
        fixed, trace = calibrate(first, prior, views, sensor, mask, n, z, 8.0)
        self.assertIs(fixed, sensor)
        self.assertIsNone(trace["selected"])
        self.assertLess(trace["baseline"]["heldError"], 1.0e-5)
        start = replace(second, offset=second.offset + [1.0, -1.0, 0.6])
        fitted, logs = calibrate(first, prior, views, start, mask, n, z, 8.0)
        row = logs["trials"][logs["selected"]]
        self.assertTrue(improves(logs["baseline"], row))
        self.assertLess(row["heldError"], logs["baseline"]["heldError"] * 0.25)
        self.assertLess(abs(fitted.aspect - sensor.aspect), abs(1.0 - sensor.aspect) * 0.5)
        self.assertEqual(row["camera"], fitted.record())
        for check in logs["trials"]:
            self.assertEqual(check["held"], logs["baseline"]["held"])
        for copy, arr in zip(originals, [*prior, mask, n, z], strict=True):
            np.testing.assert_array_equal(copy, arr)

    def test_no_single_error_can_buy_new_holes(self):
        original = {"unreachable": 3, "outside": 25, "heldError": 0.74}
        better = {"unreachable": 2, "outside": 24, "heldError": 0.73}
        self.assertTrue(improves(original, better))
        self.assertFalse(improves(original, original))
        for key in original:
            self.assertFalse(improves(original, {**better, key: original[key] + 1}))


if __name__ == "__main__":
    unittest.main()
