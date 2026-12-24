import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / k)
    for k in (
        "pipeline",
        "proof/98-sculpt",
        "proof/83-body",
        "proof/100-cast",
        "proof/101-alignment",
    )
]

from inspection.body_pose import (
    observed,
    calibrate,
    articulation,
    projected_links,
    rank,
)
from inspection.charts import strips, grid, sensor, sample, Sample, compare, unit
from inspection.measure import Reading


class Poses(unittest.TestCase):
    def setUp(self):
        self.p = np.array(
            [
                [164, 1343, 17],
                [-164, 1343, 17],
                [292, 1103, 24],
                [-292, 1103, 24],
                [98, 878, 21],
                [-98, 878, 21],
                [88, 481, 14],
                [-88, 481, 14],
                [72, 83, -4],
                [-72, 83, -4],
                [434, 906, 70],
                [-434, 907, 70],
            ],
            float,
        )
        self.r = np.eye(3)
        self.size = np.array([682, 1023])
        self.uv = self.p[:, :2] * [0.54, -0.54] + [341.0, 953.0]
        self.c = np.ones(12)
        self.height = 1714.0
        self.knee = next(s for s in strips() if s.name == "left_knee")

    def fit(self, xy):
        return calibrate(self.p, xy, self.c, self.r, self.height)

    def test_scale_and_bad_local_pose(self):
        fit = self.fit(self.uv)
        self.assertAlmostEqual(fit.scale, 0.54)
        np.testing.assert_allclose(fit.pixels(self.p), self.uv)
        v = self.uv.copy()
        v[6] += [100.0, -22.0]
        wrong = self.fit(v)
        self.assertLess(rank(fit, self.height), rank(wrong, self.height))
        self.assertLess(np.median(wrong.residuals()), 10.0)
        self.assertGreater(wrong.residuals()[6], 165.0)
        links = projected_links(self.p, v, wrong, self.height)
        self.assertEqual(links["left_thigh"]["status"], "rejected")
        self.assertEqual(links["right_thigh"]["status"], "usable")
        self.assertGreater(
            articulation(self.p, v, wrong, self.height)["left_knee"]["delta"], 30.0
        )

    def test_absence_foreshortening_and_wrong_lens(self):
        self.c[6] = 0.01
        fit = self.fit(self.uv)
        self.assertIsNone(
            articulation(self.p, self.uv, fit, self.height)["left_knee"]["delta"]
        )
        self.assertEqual(
            projected_links(self.p, self.uv, fit, self.height)["left_shin"]["status"],
            "insufficient",
        )
        v = self.uv.copy()
        v[2] = v[10]
        self.assertEqual(
            projected_links(self.p, v, self.fit(v), self.height)["left_forearm"][
                "status"
            ],
            "foreshortened",
        )
        with self.assertRaises(ValueError):
            calibrate(self.p, self.uv, self.c, -self.r, self.height)
        with self.assertRaises(ValueError):
            calibrate(self.p, self.uv, self.c * 0.0, self.r, self.height)

    def test_cross_axis_is_metric_not_elastic(self):
        p = grid(self.knee, self.uv, 0.54, self.height)
        q = grid(self.knee, self.uv * 1.35 + 0.7, 0.54 * 1.35, self.height)
        np.testing.assert_allclose(p.pixels * 1.35 + 0.7, q.pixels)
        np.testing.assert_allclose(p.basis @ p.basis.T, np.eye(3), atol=1.0e-7)
        self.assertGreater(np.linalg.det(p.basis), 0.999)
        mid = np.array(p.pixels.shape[:2]) // 2
        np.testing.assert_allclose(p.pixels[tuple(mid)], self.uv[6])
        t = self.uv.copy()
        t[6] += np.array([-18.0, -35.0])
        a = grid(self.knee, t, 0.54, self.height)
        u = a.pixels[:, 0] - a.pixels[:, -1]
        np.testing.assert_allclose(
            np.linalg.norm(u, axis=1), 168.0 * 0.54 * self.height / 1700.0
        )
        x = np.ones((1023, 682), "f")
        value = sample(Reading(np.dstack((0 * x, 0 * x, x)), x * 3.0, x > 0, 1.0), a)
        self.assertTrue(value.valid.all())
        np.testing.assert_allclose(value.z, 3.0)

    def test_anatomical_sides(self):
        obs = np.zeros((63, 3))
        obs[:, 0] = np.arange(63) / 100
        x, c = observed(obs, self.size)
        np.testing.assert_allclose(
            (x[:, 0] + 0.5) / 682,
            [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.62, 0.41],
        )


class Fields(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-40:41, -21:22] * 3.0
        self.x = x
        self.y = y
        self.bulge = 18.0 * np.exp(-0.5 * ((x / 29.0) ** 2 + (y / 49.0) ** 2))
        self.depth = 0.12 * x - 0.08 * y + 1300.0
        self.a = self.one(self.depth)
        self.b = self.one(self.depth + self.bulge)

    def one(self, z, mask=None):
        dy, dx = np.gradient(z, 3.0)
        a = unit(np.dstack([-dx, dy, np.ones_like(z)]))
        return Sample(
            a, z, np.ones_like(z, bool) if mask is None else mask, np.array([3.0, 3.0])
        )

    def test_depth_and_direction_after_removing_pose(self):
        readings = [(self.a, self.b)] * 2
        exact, m = compare(readings, readings[0], (0.0, 0.0))
        for key in ["relief_mm", "turn_deg"]:
            self.assertEqual(exact[key]["status"], "close")
            self.assertEqual(exact[key]["median_error"], 0.0)
        missing, _ = compare(readings, (self.a, self.a), (0.0, 0.0))
        self.assertEqual(missing["turn_deg"]["status"], "missing")
        self.assertEqual(missing["relief_mm"]["status"], "missing")
        reversed, _ = compare(
            readings, (self.a, self.one(self.depth - self.bulge)), (0.0, 0.0)
        )
        self.assertEqual(reversed["turn_deg"]["status"], "opposed")
        self.assertEqual(reversed["relief_mm"]["status"], "opposed")

    def test_drop_silence_occlusion_mirrors(self):
        flat = self.one(self.depth + 230.0 + 0.38 * self.x)
        row, _ = compare([(self.a, flat)] * 2, (self.a, self.a), (0.0, 0.0))
        self.assertEqual(row["relief_mm"]["status"], "weak")
        self.assertEqual(row["turn_deg"]["status"], "weak")
        self.assertGreater(row["whole_turn"]["error"], 15.0)
        lost = self.one(self.depth, self.x > 58.0)
        row, m = compare([(self.a, self.b)] * 2, (self.a, lost))
        self.assertEqual(row["status"], "insufficient")
        self.assertIsNone(m)
        noise, _ = compare(
            [(self.a, self.b), (self.a, self.one(self.depth - self.bulge))],
            (self.a, self.a),
        )
        self.assertEqual(noise["relief_mm"]["status"], "weak")

    def test_free_point_map_units(self):
        y, x = np.mgrid[:120, :80]
        xyz = np.stack([x, y, 0.15 * x + 0.25 * y + 430.0], axis=2) * 0.002
        n = unit(np.stack([0.15 + x * 0.0, -0.25 + y * 0.0, np.ones_like(x)], 2))
        a = sensor(n, xyz, x > 4, 0.5)
        b = sensor(n, xyz * 0.43 + [0.0, 0.0, 0.28], x > 4, 0.5)
        np.testing.assert_allclose(a.z, b.z, atol=0.0002)
        self.assertAlmostEqual(float(a.z[47, 19] - a.z[57, 19]), 5.0, places=4)
        with self.assertRaises(ValueError):
            sensor(n, xyz, x < 0, 0.5)


class Boundaries(unittest.TestCase):
    def test_occlusion_and_truncated_width(self):
        from inspection.profiles import cuts
        from inspection.charts import Grid

        y, x = np.mgrid[:31, :71]
        chart = Grid(np.dstack((x, y)), np.eye(3), np.array([2.0, 2.0]))
        expected = abs(x - 35) <= 11
        parts = expected.copy()
        expected[1, 35:] = True
        parts[2, 42:] = False
        expected[3, 39] = False
        widths = cuts(expected, chart, parts)
        np.testing.assert_array_equal(widths[0], [23.0, 23.0])
        self.assertTrue(np.isnan(widths[1:4, 0]).all())
        self.assertTrue(np.isfinite(widths[1:4, 1]).all())

    def test_shrinkage_and_unreliable_second_reading(self):
        from inspection.profiles import profiles

        a = np.full((2, 33, 2), 40.0)
        b = a.copy()
        b[1] -= 10
        result = profiles(a, a, b)
        self.assertEqual(result["width_rest"]["status"], "close")
        self.assertEqual(result["width_change"]["status"], "failed")
        self.assertEqual(result["width_change"]["signed"], -20.0)
        self.assertEqual(profiles(a, b, b)["width_change"]["status"], "weak")
        b[:, 5:] = np.nan
        self.assertEqual(profiles(a, a, b)["status"], "insufficient")


class Intake(unittest.TestCase):
    def test_isolated_patch_and_unsupported_studio(self):
        from inspection.fragments import outside

        y, x = np.mgrid[:320, :240]
        a = np.full((320, 240, 3), 170, "B")
        silhouette = ((x - 130) ** 2 + (y - 155) ** 2 * 0.14) < 43**2
        a[silhouette] = [70, 93, 159]
        normals = np.zeros((2, 320, 240, 3), "f")
        normals[:, :, :, 2] = 1.0
        self.assertEqual(outside(a, silhouette, normals).state, "clear")
        piece = (x - 42) ** 2 + (y - 213) ** 2 < 18**2
        a[piece] = [193, 136, 92]
        self.assertEqual(outside(a, silhouette, normals).state, "inspect")
        normals[:, piece, 0] = (x[piece] - 42) / 18.0
        normals[:, piece, 2] = np.sqrt(1.0 - normals[:, piece, 0] ** 2)
        r = outside(a, silhouette, normals)
        self.assertEqual(r.state, "failed")
        self.assertEqual(len(r.components), 1)
        self.assertTrue(r.mask[213, 42])
        self.assertFalse((r.mask & silhouette).any())
        self.assertEqual(
            outside(np.full_like(a, 160), silhouette, normals).state, "insufficient"
        )
