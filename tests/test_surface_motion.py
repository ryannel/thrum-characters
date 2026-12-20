"""Motion must respect camera Jacobians and mesh connectivity at any scale."""

import unittest
import numpy as np
from tests.test_surface_rim_transport import patch, scene
from surface_motion import (
    System,
    partition,
    skew,
    motion_jacobian,
    coupling,
    interpolate,
)


class PatchMotion(unittest.TestCase):
    def test_derivative_of_rigid_motion(self):
        from scipy.spatial.transform import Rotation

        rng = np.random.default_rng(39)
        q = rng.normal(size=(100, 3))
        a = rng.normal(size=q.shape)
        omega = rng.normal(size=q.shape)
        u = rng.normal(size=q.shape)
        h = 1.0e-6
        direct = (
            Rotation.from_rotvec(omega * h).apply(q)
            + h * u
            - Rotation.from_rotvec(-omega * h).apply(q)
            + h * u
        ) / (2 * h)
        test = motion_jacobian(q, a)
        np.testing.assert_allclose(
            (test * np.c_[u, omega]).sum(1), (direct * a).sum(1), atol=2.0e-8
        )
        np.testing.assert_allclose(
            (skew(q) @ a[:, :, None])[:, :, 0], np.cross(q, a), atol=1.0e-8
        )

    def test_rotation_and_translation_on_oblique_surface(self):
        v, t = patch(31, 2.0)
        v[:, 2] += np.cos(v[:, 0] * 0.15) + np.sin(v[:, 1] * 0.18)
        origin = np.array([0.3, 1.3, 1.9])
        w = np.array([0.11, 0.22, -0.13])
        move = np.array([1.2, -3.3, 2.4])
        p = partition(v, t, 3.8)
        x = np.column_stack(
            (
                (move + np.cross(w, p.centers - origin)) / p.size,
                np.tile(w, (len(p.area), 1)),
            )
        )
        K = coupling(p, 3.0, 0.5)
        np.testing.assert_allclose(K @ x.ravel(), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(
            interpolate(v, t, p, x, 0.62), move + np.cross(w, v - origin), atol=4.0e-6
        )

    def test_graph_does_not_span_air(self):
        v, t = patch(17, 0.025)
        n = len(v)
        v = np.vstack((v, v + [0.0, 0.0, 1.0e-6]))
        t = np.r_[t, t + n]
        p = partition(v, t, 3.0)
        a, b = p.labels[:n], p.labels[n:]
        self.assertFalse(set(a) & set(b))
        eq = System(p)
        eq.add(
            np.asarray([a[n // 2]]),
            np.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
            np.ones(1),
            np.ones(1),
        )
        x, audit = eq.solve(stiffness=3.0, bending=0.32, damping=0.25)
        self.assertLess(audit["ratio"], 0.01)
        dx = interpolate(v, t, p, x, 0.54)
        np.testing.assert_array_equal(dx[n:], 0.0)
        self.assertGreater(dx[n // 2, 0], 0.1)


class VisibleLayer(unittest.TestCase):
    def test_shared_ranges_and_crossings(self):
        from depth.section import raster_camera
        from patch_fit import recover

        for scale in (0.1, 1.0, 25.0):
            for error in (0.0, 3.0):
                with self.subTest(scale=scale, offset=error):
                    v, t, n, e = scene(error, scale=scale)
                    saved = v.copy()
                    for _ in range(6 if error else 1):
                        dx, log = recover(
                            v,
                            t,
                            [e],
                            30 * scale,
                            pitch=0.0065,
                            stride=0.014,
                            blur=0.012,
                            poles=1.0,
                            depth=1.0,
                            depth_scale=0.04634,
                            outlines=0.0,
                            sections=1.0,
                            width=0.024,
                            section_options={"reach": 0.24},
                            max_step=0.05,
                            blend=0.68,
                            damping=1.3,
                        )
                        self.assertGreater(log["views"][e.name]["sections"]["used"], 0)
                        v += dx
                    z = raster_camera(
                        e.camera,
                        np.float32(e.camera.project(v)),
                        t,
                        161,
                        161,
                        exterior_only=True,
                    )[2]
                    np.testing.assert_array_equal(z > scale * 5, e.z > scale * 5)
                    np.testing.assert_array_equal(v[n:], saved[n:])
                    np.testing.assert_array_equal(v[:, 2], saved[:, 2])
                    if not error:
                        np.testing.assert_array_equal(v, saved)

    def test_move_only_projected_edge(self):
        from patch_fit import recover
        from depth.section import raster_camera

        for sc in (0.1, 1.0, 25.0):
            v, t, n, e = scene(3.0, scale=sc)
            saved = v.copy()

            def depth():
                return raster_camera(
                    e.camera,
                    np.float32(e.camera.project(v)),
                    t,
                    161,
                    161,
                    exterior_only=True,
                )[2]

            before = depth()
            self.assertEqual(int(((before > sc * 5) != (e.z > sc * 5)).sum()), 720)
            for _ in range(6):
                step, log = recover(v, t, [e], sc * 30.0)
                v += step
                np.testing.assert_array_equal(v[n:], saved[n:])
                np.testing.assert_array_equal(v[:n, 2], saved[:n, 2])
            after = depth()
            self.assertEqual(int(((after > sc * 5) != (e.z > sc * 5)).sum()), 0)
            np.testing.assert_allclose(after[e.domain], e.z[e.domain], atol=2.0e-6 * sc)

    def test_no_motion_from_invalid_or_correct_maps(self):
        from dataclasses import replace
        from patch_fit import recover

        v, t, n, e = scene(0.0)
        e = replace(e, normal=np.broadcast_to([0.0, 0.0, 1.0], e.normal.shape).copy())
        for data in [e, replace(e, valid=np.zeros_like(e.domain), z=e.z + 7.0)]:
            step, _ = recover(v, t, [data], 30.0)
            np.testing.assert_array_equal(step, 0.0)

    def test_smooth_disagreement_and_changing_layer(self):
        from patch_fit import ordered_overlap

        grid = np.arange(100, dtype=float).reshape(10, 10)
        ramp = grid * 0.04
        on = np.ones_like(grid, dtype=bool)
        np.testing.assert_array_equal(ordered_overlap(ramp, ramp + 3.0, on, 1.0, 2), on)
        a, b = ramp.copy(), ramp.copy()
        a[:, 5:] += 3.0
        b[:, 3:] += 3.0
        ok = ordered_overlap(a, b, on, 1.0, 2)
        np.testing.assert_array_equal(ok[:, 3:5], False)
        np.testing.assert_array_equal(ok[:, :3], True)
        np.testing.assert_array_equal(ok[:, 5:], True)

    def test_normal_motion_is_the_derivative_of_one_shape_change(self):
        from scipy.spatial.transform import Rotation
        from patch_fit import terms

        rng = np.random.default_rng(42)
        q, n, u, w = rng.normal(size=(4, 37, 3))
        field = rng.normal(size=(37, 3, 3))

        def error(h):
            R = Rotation.from_rotvec(h * w)
            p = R.apply(q) + h * u
            return R.apply(n) - np.einsum("ijk,ik->ij", field, p)

        J = terms(n, q, field)
        np.testing.assert_allclose(
            np.einsum("ijk,ik->ij", J, np.c_[u, w]),
            (error(1.0e-6) - error(-1.0e-6)) / 2.0e-6,
            atol=1.0e-8,
        )
