"""Known shape, wrong camera and held front tests of the source-only solve."""

from pathlib import Path
import sys
import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.section import Sensor
from depth.camera import Camera
from outline_fit import balance, projection, outline_fit
from outline_probe import evaluate, prepare


def ball(unit=1.0):
    y, x = np.ogrid[-50:51, -50:51]
    mask = x * x + y * y <= 36 * 36
    return [
        prepare("view" + str(i), Camera(r, 1.0 / unit, [50.0, 50.0, 0.0]), mask)
        for i, r in enumerate(
            Rotation.from_euler(
                "y", [[0], [90], [180], [-90]], degrees=True
            ).as_matrix()
        )
    ]


class TestCameraEnvelope(unittest.TestCase):
    def test_limit_derivative(self):
        dz = np.array([[-3, 1, 0.1], [-1, -1, 0], [0, 0, 0], [2.0, -1.0, -1.0]])
        spill = np.array([[8.0, 8.0, 7.0], [5, 4, 6], [1, 1, 1], [9, 9, 3.0]])
        w = balance(spill, dz, 1.0e-6)
        np.testing.assert_allclose(w.sum(1), 1)
        np.testing.assert_allclose((w * dz).sum(1), 0, atol=1e-14)
        np.testing.assert_allclose((w * spill).sum(1), spill.max(1))
        self.assertTrue((w >= 0.0).all())

    def test_perspective_derivative(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(27, 3))
        r = Rotation.from_euler("xyz", [-0.7, 0.3, 0.2]).as_matrix()
        for c in [
            Camera(r, 2.0, [1.0, 2.0, 3.0]),
            *[
                Sensor(r, 2.1, [7.0, 14.0, 3.0], [12.0, 21.0], k, 0.941)
                for k in (0.0, 0.04)
            ],
        ]:
            truth = np.stack(
                [
                    (c.project(points + e * 1.0e-5) - c.project(points - e * 1.0e-5))[
                        :, :2
                    ]
                    / 2.0e-5
                    for e in np.eye(3)
                ],
                axis=-1,
            )
            np.testing.assert_allclose(
                projection(c, points), truth, rtol=1.0e-6, atol=1.0e-6
            )

    def test_identical_sphere(self):
        images = ball()
        new, a = outline_fit(images, 30.0)
        self.assertEqual(a["objective"], 0.0)
        for old, now in zip(images, new):
            self.assertIs(now.camera, old.camera)

    def test_shift_recovers_in_pixel_units(self):
        for size in (0.06, 1.0, 50.0):
            images = ball(size)
            c = images[2].camera
            images[2] = replace(images[2], camera=replace(c, offset=[54.0, 46.0, 0.0]))
            opts = dict(
                iters=12,
                weight=0.004,
                limit=[0.03, 0.03, 0.03, 0.02, 0.1, 0.1],
                scale=0.05,
            )
            new, a = outline_fit(images, 30.0 * size, **opts)
            self.assertIs(images[0].camera, new[0].camera)
            self.assertEqual(a["changes"][0], [0.0] * 6)
            self.assertLess(float(np.max(abs(new[2].camera.offset[:2] - 50))), 0.9)
            prior = list(evaluate(images, 30.0 * size, step=1))
            now = list(evaluate(new, 30.0 * size, step=1))
            self.assertLess(
                sum(r["outside"] for r in now), 0.12 * sum(r["outside"] for r in prior)
            )
            self.assertTrue(
                all(b[0] < a[0] for a, b in zip(a["history"], a["history"][1:]))
            )

    def test_input_guards(self):
        images = ball()
        with self.assertRaises(ValueError):
            outline_fit(images, 0.0)
        with self.assertRaises(ValueError):
            outline_fit(images[:1], 1.0)

    def test_interior_and_contours_recover_one_bad_camera(self):
        from depth.shell.field import Exposure
        from cross_view import solve

        y, x = np.mgrid[-50:51, -50:51].astype(float)
        z = np.sqrt((36**2 - x * x - y * y).clip(min=0))
        n = np.stack([x, -y, z], axis=-1) / 36.0
        sources = ball()
        sources[2] = replace(
            sources[2], camera=replace(sources[2].camera, offset=[52.5, 47.0, 3.0])
        )
        ex = [Exposure(a.key, a.camera, a.mask, z, n, a.mask) for a in sources]
        changed, fit = solve(
            sources,
            30.0,
            ex,
            pitch=0.038,
            stride=3,
            limit=[0.03, 0.03, 0.03, 0.025, 0.1, 0.1, 0.18],
        )
        self.assertIs(sources[0], changed[0])
        self.assertEqual(changed[0].camera.record(), ex[0].camera.record())
        errors = np.abs([a.camera.offset - [50.0, 50.0, 0.0] for a in changed])
        self.assertLess(float(errors.max()), 0.6)
        self.assertTrue(
            np.all(fit["history"][-1][0] < np.asarray(fit["history"][0][0]))
        )


class TurntableTests(unittest.TestCase):
    def setUp(self):
        self.axis = np.array([0, 0.995, 0.10])
        self.axis /= np.linalg.norm(self.axis)
        angles = np.radians([0, 36, 82, 127, 178, 221, 280, 325])
        level = Rotation.from_rotvec(angles[:, None] * self.axis).as_matrix()
        poles = Rotation.from_euler("x", [[77], [-69]], degrees=True).as_matrix()
        self.r = np.concatenate((level, poles), axis=0)
        self.counts = np.arange(10) + 100
        self.par = np.zeros((10, 7))

    def test_tilted_turntable_without_exact_yaw(self):
        from turntable_axis import level_indices, linearize

        np.testing.assert_array_equal(level_indices(self.r), np.arange(8))
        _, g, value, axis = linearize(self.r, self.par, self.counts)
        np.testing.assert_allclose(axis, self.axis, atol=1e-12)
        self.assertAlmostEqual(value, 0.0)
        np.testing.assert_allclose(g, 0.0, atol=1e-8)
        _, _, fixed, _ = linearize(self.r, self.par, self.counts, vertical=True)
        self.assertGreater(fixed, 0.0)

    def test_derivative_and_excluded_cameras(self):
        from turntable_axis import linearize

        self.par[2, :3] = [0.07, 0.0, -0.02]
        h, g, cost, _ = linearize(self.r, self.par, self.counts)
        np.testing.assert_array_equal(h[:7], 0.0)
        np.testing.assert_array_equal(h[-14:], 0.0)
        np.testing.assert_array_equal(g.reshape(-1, 7)[:, 3:], 0.0)
        for k in (1, 2, 6):
            for j in (0, 1, 2):
                dp = np.zeros_like(self.par)
                dp[k, j] = 1.0e-5
                hi, lo = (
                    linearize(self.r, self.par + d, self.counts)[2] for d in (dp, -dp)
                )
                self.assertAlmostEqual(g[7 * k + j], (hi - lo) / 4.0e-5, delta=0.005)
        candidate = self.par - np.linalg.solve(h + np.eye(len(g)), g).reshape(-1, 7)
        self.assertLess(linearize(self.r, candidate, self.counts)[2], cost / 100)

    def test_no_axis_and_bad_weights_fail(self):
        from turntable_axis import linearize

        for r, counts in (
            (self.r, [1]),
            (self.r, [float("nan")] * 10),
            (np.tile(np.eye(3), (10, 1, 1)), self.counts),
        ):
            with self.assertRaises(ValueError):
                linearize(r, self.par, counts)
