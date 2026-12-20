"""Source-independent tests for the final pass on a joined sculpt."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.camera import Camera
from depth.section import Sensor
from depth.shell.field import Exposure
from depth.shell.base_disk import detach
from depth.shell.match import raster_normals
from depth.shell.surface import normals
from depth.shell.turns import bends
from clay.neutral_export import verify
from condition_edges import flow, rounded
from contribution import compatible
from transverse import refine, gradient, rays


def barrel(parts=80, levels=36):
    """Slightly flared barrel with a rounded end and an open bottom."""
    a = np.linspace(0, 2 * np.pi, parts, endpoint=False)
    y = np.linspace(-0.75, 0.72, levels)
    radius = np.sqrt(1.0 - (np.maximum(0.0, y) / 0.75) ** 2) * (0.61 - 0.08 * y)
    x = radius[:, None] * np.sin(a)
    z = radius[:, None] * np.cos(a)
    v = np.stack([x, y[:, None] + 0.035 * x, z], axis=-1).reshape(-1, 3)
    ix = np.arange(len(v)).reshape(levels, parts)
    i, j = ix[:-1].ravel(), np.roll(ix[:-1], -1, axis=1).ravel()
    top = np.column_stack([ix[-1], np.roll(ix[-1], -1), np.full(parts, len(v))])
    t = np.vstack([np.c_[i, j, j + parts], np.c_[j + parts, i + parts, i], top])
    return np.vstack([v, [0.0, 0.75, 0.0]]), np.int32(t)


def plate(name, scale, degrees, v, t):
    rotation = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
    camera = Camera(rotation, 121.0 / scale, np.array([102.5, 102.5, 0.0]))
    n, m, d = raster_normals(
        camera, (206, 206), v, t, normals(v, t), exterior_only=True
    )
    return Exposure(name, camera, m, d, n, m)


class TestFinalPass(unittest.TestCase):
    def test_round_end_is_removable_without_moving_the_rim(self):
        v, t = barrel()
        for scale in [0.01, 1.0, 85.0]:
            x, f, disk = rounded(
                v * scale, t, scale, spacing=0.04, blur=0.05, pitch=0.04
            )
            self.assertTrue(verify(x, f, attachment=False)["topology"]["closed"])
            self.assertGreater(bends(x, f).min(), 0.0)
            points, faces = detach(x, f, disk)
            np.testing.assert_array_equal(points, v * scale)
            np.testing.assert_array_equal(faces, t)
            self.assertEqual(len(f) - len(t), disk["inferredFaces"])
        with self.assertRaises(ValueError):
            rounded(v, t, 1.0, layers=1)

    def test_clean_curvature_and_widths_are_a_fixed_point(self):
        v, t = barrel()
        self.assertGreater(bends(v, t).min(), 0.0)
        sensors = [plate(str(a), 1.0, a, v, t) for a in [0, -90, 90, 180]]
        for op in [flow, refine]:
            move, metrics = op(v, t, sensors, 1.0)
            np.testing.assert_array_equal(move, np.zeros_like(v))

    def test_local_width_change_is_recovered_along_primary_rays(self):
        source, t = barrel()
        for scale in [0.02, 1.0, 120.0]:
            v = source * scale
            desired = v.copy()
            bump = (
                0.054
                * scale
                * np.exp(-2.0 * source[:, 0] ** 2 - 8.0 * (source[:, 1] - 0.06) ** 2)
                * (source[:, 2] > 0.0)
            )
            desired[:, 2] += bump
            sensors = [plate(str(a), scale, a, desired, t) for a in (0, -90, 90, 180)]
            update, _ = refine(v, t, sensors, scale)
            np.testing.assert_array_equal(update[:, :2], np.zeros_like(v[:, :2]))
            self.assertGreater(update[bump > 0.049 * scale, 2].mean(), 0.024 * scale)
            self.assertLess(
                np.max(np.abs(update[source[:, 2] < -0.55, 2])), 0.005 * scale
            )
            if scale == 0.02:
                result = update / scale
            else:
                np.testing.assert_allclose(update / scale, result, atol=0.001)

    def test_opposing_width_votes_do_not_build_a_second_surface(self):
        p = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        camera = Sensor(
            np.eye(3),
            180.0,
            np.array([135.0, 89.0, 0.0]),
            np.array([140.0, 100.0]),
            0.14,
            1.08,
        )
        dx = gradient(
            p,
            camera,
            p,
            np.array([0.1, -0.1]),
            np.array([1.0, 1.0]),
            1.0,
            (0.5, 0.4, 0.5),
            0.05,
        )
        np.testing.assert_array_equal(dx, np.zeros_like(dx))
        v = np.vstack([p, [0.23, 0.42, 0.71], [-0.27, 0.09, -0.9]])
        moved = v + 0.043 * rays(camera, v)
        np.testing.assert_allclose(
            camera.project(moved)[:, :2], camera.project(v)[:, :2], atol=1.0e-9
        )

    def test_optional_refinement_cannot_mix_sheets_or_cameras(self):
        base = dict(
            used=list(range(10)),
            sheet="a",
            stage=10,
            solverKey="first",
            range={"a": 1},
            cameras=["x"],
            key="old",
        )
        after = dict(
            base,
            parentKey="old",
            parentSolver="first",
            refined=True,
            key="new",
            solverKey="second",
        )
        compatible(base, after, refinement=True)
        for edit in [
            dict(parentKey="other"),
            dict(cameras=["y"]),
            dict(range={}),
            dict(sheet="b"),
            dict(parentSolver="second"),
            dict(stage=9),
            dict(used=[]),
        ]:
            with self.assertRaises(ValueError):
                compatible(base, dict(after, **edit), refinement=True)
        with self.assertRaises(ValueError):
            compatible(base, after)

    def test_inferred_closure_never_changes_the_original_open_surface(self):
        from checked_build import close_again
        from depth.shell.base_disk import seal

        v, f = barrel()
        start, tri, plate = seal(v, f, 1.0)
        # Model a collapsed inferred part. The skin is independently valid.
        start[len(v) :] = v[0]
        end, faces, disk, attempts = close_again(start, tri, plate, 1.0)
        self.assertEqual(attempts[-1]["hits"], 0)
        x, t = detach(end, faces, disk)
        np.testing.assert_array_equal(x, v)
        np.testing.assert_array_equal(t, f)
        verify(end, faces, attachment=False)
        with self.assertRaises(ValueError):
            close_again(start, tri, {**plate, "vertices": len(v) - 1}, 1.0)

    def test_internal_break_survives_sensor_blur_and_rejects_a_linear_slope(self):
        import cv2
        from layers import detect
        from types import SimpleNamespace

        y, x = np.mgrid[:120, :160]
        mask = (x > 15) & (x < 145) & (y > 8) & (y < 112)
        c = SimpleNamespace(scale=120.0)
        flat = np.float32((x - 80) * 0.027)
        params = dict(scale=0.018, drop=0.09, margin=0.13, sharp=0.54)
        res = detect(flat, mask, c, 1.0, **params)
        self.assertEqual(len(res.xy), 0)
        data = cv2.GaussianBlur(np.float32(x < 80) * 0.23, (0, 0), 1.25)
        a = detect(data, mask, c, 1.0, **params)
        self.assertGreater(len(a.xy), 50)
        self.assertLess(float(np.max(abs(a.xy[:, 0] - 79.5))), 0.65)
        self.assertGreater(float(a.direction[:, 0].min()), 0.99)
        b = detect(data * 9.0, mask, SimpleNamespace(scale=120.0 / 9.0), 9.0, **params)
        np.testing.assert_allclose(a.xy, b.xy, atol=0.001)
        np.testing.assert_allclose(a.near * 9.0, b.near, atol=0.00001)

    def test_equal_shapes_and_new_branch_at_the_extremity(self):
        from chords import chords

        y, x = np.mgrid[:130, :150]
        a = (x - 70) ** 2 + (y - 55) ** 2 < 32**2
        b = np.roll(a, 3, axis=0)
        u, v, gap, w, bias = chords(a, a, 100.0, 1)
        np.testing.assert_array_equal(gap, 0.0)
        np.testing.assert_array_equal(bias, 0.0)
        _, _, gap, _, bias = chords(a, b, 100.0, 1, offset=0.0)
        np.testing.assert_array_equal(gap, 0.0)
        self.assertAlmostEqual(bias[1], 0.03)
        b[94:117, 48:66] = 1
        u, *_ = chords(a, b, 100.0, 1, offset=0.0)
        self.assertLess(max(u), 48)

    def test_surface_relief_and_layer_solve_preserve_an_exact_input(self):
        from layers import refine as contours
        from relief_field import recover

        v, t = barrel()
        sensors = [plate(str(a), 1.0, a, v, t) for a in range(0, 360, 45)]
        for op in (contours, recover):
            with self.subTest(op=op.__name__):
                move, _ = op(v, t, sensors, 1.0)
                self.assertLess(float(np.max(abs(move))), 2.0e-5)

    def test_relief_reacts_to_a_small_observed_feature(self):
        from relief_field import recover
        from depth.shell.surface import normals

        v, t = barrel(120, 54)
        requested = v.copy()
        local = np.exp(-((v[:, 0] - 0.12) ** 2 + (v[:, 1] - 0.02) ** 2) / 0.009) * (
            v[:, 2] > 0.0
        )
        requested[:, 2] += 0.017 * local
        sensors = [plate(str(a), 1.0, a, requested, t) for a in range(0, 360, 45)]
        changed, _ = recover(v, t, sensors, 1.0, softness=0.0)
        region = local > 0.3
        target = normals(requested, t)
        old = np.linalg.norm((target - normals(v, t))[region])
        after = np.linalg.norm((target - normals(v + changed, t))[region])
        self.assertLess(after, 0.8 * old)
        self.assertGreater(float(changed[local.argmax(), 2]), 0.003)
