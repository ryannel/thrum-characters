"""Permitted edge movement depends on support, projection and topology."""

import unittest
import numpy as np
from tests.test_surface_rim_transport import patch, scene
from projected_bounds import fraction, protect, spread
from depth.section import raster_camera


class TestBounds(unittest.TestCase):
    def test_projective_allowance_both_directions(self):
        motion = np.array([4.0, -4.0, 0.0, -2.0, 5.0, 3.0])
        gap = np.array([2.0, 3.0, 0.0, -3.0, -3.0, 0.0])
        for ratio in [0.23, 1.0, 4.0]:
            f = fraction(motion, gap, 0.25, ratio)
            pixels = motion * f * ratio / (1.0 + f * (ratio - 1))
            np.testing.assert_allclose(pixels, [2.25, -0.25, 0, -2, 0.25, 0.25])
        np.testing.assert_equal(fraction(np.array([0, 2]), 0, 0), [1, 0])
        with self.assertRaises(ValueError):
            fraction(motion, gap, 0, -1)

    def test_bounds_stop_at_disconnected_layer(self):
        v, t = patch(13, 0.0)
        n = len(v)
        v = np.r_[v, v + [0.0, 0.0, 0.001]]
        t = np.r_[t, t + n]
        initial = np.ones(2 * n)
        initial[n // 2] = 0.0
        for scale in [0.002, 1, 40]:
            f = spread(v * scale, t, initial, 4 * scale, 0)
            np.testing.assert_array_equal(f[n:], 1.0)
            np.testing.assert_allclose(
                f[n // 2 : n // 2 + 6], [0.0, 0.25, 0.5, 0.75, 1, 1]
            )
            smoothed = spread(v * scale, t, initial, 4 * scale, scale)
            np.testing.assert_array_equal(smoothed[n:], 1.0)
            self.assertTrue((smoothed <= initial).all())

    def test_preserve_correct_silhouettes_and_depth_steps(self):
        for size in (0.03, 1.0, 62.5):
            scale = size / 30.0
            v, t, n, e = scene(0, scale=scale)
            wrong = np.zeros_like(v)
            wrong[:, 0] = 2 * scale
            correct, log = protect(
                v, t, wrong, [e], size, pitch=1 / 60.0, slack=0.0, width=0.30
            )
            self.assertGreater(log["bounded"], 0)
            self.assertGreater(log["views"][e.name]["interior"], 0)
            self.assertGreater(log["views"][e.name]["clippedRim"], 0)
            f, _, z = raster_camera(
                e.camera,
                np.float32(e.camera.project(v + correct)),
                t,
                161,
                161,
                exterior_only=True,
            )
            np.testing.assert_array_equal(e.domain, f >= 0)
            np.testing.assert_array_equal(e.z > 5 * scale, z > 5 * scale)
            self.assertGreater(correct[n // 2, 0], 0.0)
            along = np.zeros_like(v)
            along[:, 2] = scale
            kept, _ = protect(v, t, along, [e], size, pitch=1 / 60.0)
            np.testing.assert_array_equal(along, kept)

    def test_moving_a_displaced_edge_stays_possible(self):
        v, t, n, e = scene(2)
        dx = np.zeros_like(v)
        dx[:n, 0] = 2.0
        protected, _ = protect(v, t, dx, [e], 30.0, pitch=1 / 60.0, width=0.3)
        f, _, z = raster_camera(
            e.camera,
            np.float32(e.camera.project(v + protected)),
            t,
            161,
            161,
            exterior_only=True,
        )
        self.assertLess(int(((z > 5) != (e.z > 5)).sum()), 0.1 * (4 * 60 * 2))
        np.testing.assert_array_equal(protected[n:], 0.0)

    def test_only_the_sensed_component_is_constrained(self):
        for size in (0.03, 1.0, 62.5):
            scale = size / 30.0
            v, t, n, e = scene(0, scale=scale)
            wrong = np.zeros_like(v)
            wrong[:, 0] = 2 * scale
            wrong[:, 2] = scale
            kept, report = protect(
                v,
                t,
                wrong,
                [e],
                size,
                pitch=1 / 60.0,
                slack=0.0,
                normal_only=True,
                width=0.10,
            )
            np.testing.assert_array_equal(kept[:, 2], wrong[:, 2])
            self.assertGreater(report["bounded"], 0)
            self.assertLess(float(np.median(np.abs(kept[:n:31, 0]))), 0.3 * scale)
            self.assertGreater(float(kept[n // 2, 0]), 1.7 * scale)
            zeroed = np.zeros_like(wrong)
            np.testing.assert_array_equal(
                protect(v, t, zeroed, [e], size, normal_only=True, width=0.10)[0],
                zeroed,
            )
