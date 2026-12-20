"""Camera authority and disocclusion tests with no character data."""

import unittest
import numpy as np
from tests.test_surface_finish import barrel, plate
from consensus import intersect, refine, reliability


def views(x, t, span):
    return [plate(str(a), span, a, x, t) for a in (0, -45, -90, 90, 180)]


def solve(x, images, rows, robust=0.01):
    return intersect(
        x, images, rows, 1.0, front=1, back=1, poles=1, oblique=1,
        floor=0.02, spread=0.07, ridge=1e-6, limit=10,
        iterations=6, robust=robust,
    )


class TestConsensus(unittest.TestCase):
    def test_exact_native_surface_after_downsampling(self):
        v, t = barrel(40, 18)
        for span in (0.025, 1.0, 130.0):
            x = v * span
            observations = views(x, t, span)
            dx, info = refine(x, t, observations, span)
            self.assertGreater(min(info["samples"].values()), 0)
            np.testing.assert_array_equal(dx, np.zeros_like(dx))
            coarse, _ = refine(x, t, observations, span, pitch=0.016)
            self.assertLess(float(np.max(abs(coarse))) / span, 1e-6)

    def test_same_width_recovery_in_different_units(self):
        v, t = barrel(40, 18)
        expected = None
        for span in (0.025, 1.0, 130.0):
            x = v * span
            target = x * [0.945, 1.0, 1.0]
            dx, _ = refine(x, t, views(target, t, span), span)
            error = np.linalg.norm(target - (x + dx))
            self.assertLess(error, 0.5 * np.linalg.norm(target - x))
            if expected is not None:
                np.testing.assert_allclose(dx / span, expected, atol=1e-7)
            expected = dx / span

    def test_one_camera_does_not_constrain_travel_along_its_ray(self):
        v, t = barrel(12, 9)
        front, side = views(v, t, 1.0)[::2][:2]
        x = v[:2]
        rows = np.zeros((2, 2, 4))
        rows[:, 0] = [1.0, 0.03, -0.02, 0.0013]
        rows[1, 1] = [1.0, 0.04, -0.02, 0.002]
        actual = solve(x, [front, side], rows)
        np.testing.assert_allclose(
            actual, [[0.03, 0.02, 0.0], [0.03, 0.02, -0.04]], atol=1e-6
        )
        self.assertTrue(np.all(solve(x, [front, side], rows * 0.0) == 0))

    def test_correlated_or_contradictory_samples_are_not_extra_cameras(self):
        rows = np.array([
            [1.0, 0.03, 0.00, 0.0009],
            [10.0, 0.30, 0.00, 0.009],
            [1.0, 0.03, 0.00, 0.0109],
            [0.0, 0.00, 0.00, 0.0],
        ])
        motion, weights = reliability(rows, floor=0.02, spread=0.05)
        np.testing.assert_allclose(motion[:3, 0], [0.03] * 3)
        self.assertLess(weights[1], 1.03 * weights[0])
        self.assertLess(weights[2], weights[0] / 4)
        self.assertEqual(weights[3], 0.0)

    def test_disagreeing_height_preserves_consistent_width(self):
        v, t = barrel(12, 9)
        sensors = views(v, t, 1.0)
        x = v[:1]
        motion = np.array([0.03, 0.02, -0.04])
        obs = np.array([s.camera.R[:2] @ motion * [1.0, -1.0] for s in sensors])
        obs[1, 1] += 0.15
        rows = np.column_stack([np.ones(len(obs)), obs, (obs**2).sum(1)])[None]
        raw = solve(x, sensors, rows, robust=0.0)[0]
        robust = solve(x, sensors, rows)[0]
        np.testing.assert_allclose(robust[[0, 2]], motion[[0, 2]], atol=1e-6)
        self.assertLess(abs(robust[1] - motion[1]), abs(raw[1] - motion[1]) / 5)

