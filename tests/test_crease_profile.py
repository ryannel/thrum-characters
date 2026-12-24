"""Signed fold response on calibrated synthetic geometry with known derivatives."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.creases import peaks, section, compared, shape_check, compatibility
from inspection.measure import Reading
from inspection.projection import draw, directions, unit
from inspection.plane import Plane
from harness.stage import Lens
from harness.crease_fit import bilinear, normal_operator, derivative, solve
from harness.expression_ridge import layers
from harness.crease_banks import blend, combine


class Profile(unittest.TestCase):
    def setUp(self):
        step = 0.10
        y, x = (np.mgrid[:121, :161] - np.array([60.0, 80.0])[:, None, None]) * step
        self.step = step
        self.x = x
        self.y = y
        self.axis = np.array(
            [[80.0, 60.0, 1.0, 0.0, 1.0, 0.51], [80.0, 60.0, 0.0, 1.0, 1.0, 0.51]]
        )
        self.mask = np.ones_like(y, bool)
        self.flat = self.groove(0.0)
        self.crease = self.groove(0.15)

    def groove(self, height, vertical=True):
        t = self.x if vertical else self.y
        z = -height * np.exp(-0.5 * (t / 0.68) ** 2)
        gy, gx = np.gradient(z, self.step)
        normal = unit(np.stack([-gx, gy, np.ones_like(z)], 2))
        return Reading(normal, z, self.mask.copy(), self.step)

    def test_normal_and_depth_sign_relative_to_optical_axis(self):
        for i, k in enumerate([True, False]):
            f = section(self.groove(0.15, k), self.step, self.axis)
            self.assertTrue(f.good.all())
            self.assertGreater(f.turn[i], 12.0)
            self.assertGreater(f.sag[i], 0.06)
            self.assertLess(abs(f.turn[1 - i]), 0.001)
            self.assertLess(abs(f.sag[1 - i]), 0.001)

    def test_crease_disappearing_and_reversed(self):
        for first, second in [(self.flat, self.crease), (self.crease, self.flat)]:
            for model, label in [
                ((first, second), "close"),
                ((second, first), "opposed"),
                ((first, first), "deficit"),
            ]:
                result = compared([(first, second)] * 2 + [model], self.step, self.axis)
                for k, entry in result.items():
                    self.assertEqual(entry["labels"][0], label)
                    self.assertEqual(entry["stats"]["supported"], 1)
                    self.assertEqual(entry["labels"][1], "weak")

    def test_unavailable_separate_from_disagreement(self):
        missing = self.groove(0.1)
        missing.valid[:, 80] = False
        actual = self.flat, self.crease
        r = compared([actual, actual, (self.flat, missing)], self.step, self.axis)
        self.assertEqual(r["turn"]["labels"][0], "unavailable")
        self.assertEqual(r["turn"]["stats"]["coverage"], 0.0)
        conflict = compared([actual, actual[::-1], actual], self.step, self.axis)
        self.assertEqual(conflict["turn"]["stats"]["supported"], 0)

    def test_unmeasured_shoulders_and_tangent_detect_point_overfit(self):
        sharp = np.exp(-0.5 * (self.y / 0.36) ** 2)
        z = self.crease.z * sharp
        gy, gx = np.gradient(z, self.step)
        dent = Reading(
            unit(np.stack([-gx, gy, np.ones_like(z)], 2)), z, self.mask, self.step
        )
        observed = self.flat, self.crease
        p = self.axis[:1]
        checks = shape_check([observed] * 2 + [(self.flat, dent)], p, self.step)
        self.assertGreater(checks["continuity"]["error"], 7.0)
        perfect = shape_check([observed] * 3, p, self.step)
        for k in checks:
            self.assertAlmostEqual(perfect[k]["error"], 0.0)
        empty = shape_check([observed] * 3, p[:0], self.step)
        self.assertIsNone(empty["continuity"]["error"])

    def test_depth_conflict_never_grades_and_quiet_regions_are_checked(self):
        p = np.repeat(self.axis[:1], 48, axis=0)
        p[:, 1] = np.arange(48) + 32

        def judge(z):
            source = self.flat, Reading(self.crease.normal, z, self.mask, self.step)
            out = compared([source, source, (self.flat, self.flat)], self.step, p)
            return compatibility(out["turn"], out["sag"], p)

        self.assertTrue(judge(self.crease.z)["sufficient"])
        self.assertFalse(judge(-self.crease.z)["sufficient"])
        self.assertFalse(judge(60.0 * self.crease.z)["sufficient"])
        weak = compared(
            [(self.flat, self.flat)] * 2 + [(self.flat, self.crease)], self.step, p
        )
        stats = weak["turn"]["stats"]
        self.assertEqual(stats["counts"]["spurious"], 48)
        self.assertEqual(stats["quiet_seen"], 48)
        self.assertEqual(stats["supported"], 0)

    def test_find_dark_line_reject_uniform_and_bad_units(self):
        h = np.repeat(
            np.uint8(190 - 75 * np.exp(-0.5 * (self.x / 0.4) ** 2))[:, :, None],
            3,
            axis=2,
        )
        p = peaks(h, self.step, self.mask)
        self.assertGreater(len(p), 16)
        self.assertLess(np.median(abs(p[:, 0] - 80)), 1.0)
        self.assertGreater(np.mean(abs(p[:, 2])), 0.98)
        self.assertEqual(peaks(np.zeros_like(h), self.step, self.mask).shape, (0, 6))
        self.assertFalse(len(peaks(h, self.step, self.mask & False)))
        with self.assertRaises(ValueError):
            list(layers(h, np.nan))
        with self.assertRaises(ValueError):
            section(self.flat, 1.0, np.ones((2, 6)))


class MeshSensitivity(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-5:6, -7:8]
        self.v = np.c_[
            x.ravel(), y.ravel(), (0.1 * np.cos(x) + 0.3 * np.sin(y)).ravel()
        ]
        start = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        w = x.shape[1]
        self.t = np.vstack(
            [
                np.c_[start, start + 1, start + w + 1],
                np.c_[start, start + w + 1, start + w],
            ]
        )
        self.motion = np.random.default_rng(59).normal(size=len(self.v))

    def test_analytic_cross_product_differential(self):
        n, jac = normal_operator(self.v, self.t)
        np.testing.assert_allclose(n, directions(self.v, self.t), atol=1.0e-6)
        dx = 1.0e-6

        def at(q):
            return normal_operator(self.v + q * self.motion[:, None] * n, self.t)[0]

        expected = (at(dx) - at(-dx)) / (2.0 * dx)
        np.testing.assert_allclose(
            np.column_stack([j @ self.motion for j in jac]), expected, atol=2.0e-8
        )

    def test_raster_angle_derivative(self):
        n, _ = normal_operator(self.v, self.t)
        lens = Lens(
            np.array([101, 101]),
            np.eye(3),
            np.zeros(3),
            7.0,
            np.array([50.0, 50.0]),
            0.0,
        )
        plane = Plane(lens.center, 1 / 7, (101, 101), 1 / 7)
        screen = draw(lens, plane, self.v, self.t, np.ones(len(self.t), np.uint8))
        pts = np.array(
            [[51.0, 48.0, 1.0, 0.0, 1.0, 1 / 1.3], [48.0, 51.0, 0.0, 1.0, 1.0, 1 / 1.3]]
        )
        J = derivative(self.v, self.t, screen, lens.R, pts, 1 / 7)

        def angles(dx):
            normals = normal_operator(self.v + dx * self.motion[:, None] * n, self.t)[0]
            m = screen.sample(normals, self.t)
            read = Reading(m, screen.depth, screen.hit >= 0, 1 / 7)
            return np.deg2rad(section(read, 1 / 7, pts).turn)

        eps = 1.0e-6
        np.testing.assert_allclose(
            (angles(eps) - angles(-eps)) / (2 * eps), J @ self.motion, atol=1.0e-6
        )

    def test_fusion_respects_coverage_and_rejects_duplicate_votes(self):
        shape = (12, 14)
        a = ("outer", "front", [2, 3], np.full((2, 3), 0.09), np.ones((2, 3)))
        b = ("outer", "side", *a[2:])
        c = ("opposite", "side", [7, 3], *a[3:])
        single = blend([a], shape)
        both = blend([a, b, c], shape)
        self.assertAlmostEqual(single[3, 2], both[3, 7])
        self.assertGreater(both[3, 2], single[3, 2])
        self.assertLess(both[3, 2], 0.09)
        self.assertEqual(single[1, 2], 0.0)
        with self.assertRaises(ValueError):
            blend([a, a], shape)
        with self.assertRaises(ValueError):
            combine([], [], shape, "holds")

    def test_constrained_weight_prevents_false_motion(self):
        size = (51, 49)
        samples = np.array([[23.0, 24.0], [22.0, 24.0]])
        B = bilinear(samples, size)
        prior = np.zeros(size[::-1])
        prior[24, 22] = 0.22
        hold, stats = solve(
            [(B, np.array([0.14, 0.0]))], size, prior=prior, weight=0.09, smooth=0.1
        )
        self.assertLess(hold[24, 22], 0.05)
        self.assertGreater(hold[24, 23], 0.08)
        self.assertLess(stats["linear"], stats["prior"])
        with self.assertRaises(ValueError):
            solve([(B, np.zeros(2))], size, prior=prior.T)
        prior[28, 28] = np.nan
        with self.assertRaises(ValueError):
            solve([(B, np.zeros(2))], size, prior=prior)

    def test_regularized_chart_and_padding(self):
        size = (48, 65)
        B = bilinear(np.array([[23.75, 22.0]], float), size)
        self.assertAlmostEqual(B.sum(), 1.0)
        self.assertAlmostEqual((B @ np.tile(np.arange(48), 65))[0], 23.75)
        mesh, stats = solve([(B, np.array([0.12]))], size)
        self.assertEqual(mesh.shape, (65, 48))
        self.assertGreater(mesh.max(), 0.03)
        self.assertLess(stats["linear"], stats["initial"])
        self.assertEqual(mesh[10, 10], 0.0)
        B = bilinear(np.array([[2.0, 2.0]], float), size)
        with self.assertRaises(ValueError):
            solve([(B, np.array([0.01]))], size)
