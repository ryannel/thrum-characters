"""Cross-camera displacement on a shared surface, without anatomy labels."""

import unittest
from dataclasses import replace
import numpy as np
from tests.test_surface_finish import barrel, plate
from surface_flow import walk, heat, refine, moments, velocity


class TestIntrinsicMotion(unittest.TestCase):
    def test_side_by_side_layers_do_not_leak(self):
        v, t = barrel(40, 18)
        # Vertices of a neighbouring sheet are closer than the next
        # sample of this sheet, but only the latter is connected.
        x = np.vstack((v, v + [0.0, 0.0, 1.0e-6]))
        triangles = np.vstack((t, t + len(v)))
        impulse = np.zeros((len(x), 2), "f")
        impulse[0, 0] = 1.0
        impulse[:, 1] = 1.0
        a = heat(walk(x, triangles), impulse, 0.13)
        self.assertGreater(float(a[1, 0]), 0.005)
        np.testing.assert_array_equal(a[len(v) :, 0], 0.0)
        np.testing.assert_allclose(a[:, 1], 1.0, atol=2.0e-6)
        np.testing.assert_allclose(
            heat(walk(100.0 * x, triangles), impulse, 13.0), a, atol=2.0e-6
        )

    def test_rotated_normal_equations(self):
        rng = np.random.default_rng(108)
        axis = rng.normal(size=(500, 6, 3))
        b = rng.normal(size=(500, 6))
        w = rng.uniform(size=(500, 6))
        m = moments(axis, b, w)
        a = axis.transpose(0, 2, 1) * w[:, None]
        h = a @ axis
        mean_diagonal = np.trace(h, axis1=1, axis2=2) / 3.0
        ref = np.linalg.solve(
            h + 0.08 * mean_diagonal[:, None, None] * np.eye(3), a @ b[:, :, None]
        )[:, :, 0]
        np.testing.assert_allclose(velocity(m, 0.08, 1.0e6), ref, atol=4.0e-6)

    def test_fixed_surface_and_recovery(self):
        v, t = barrel()
        for scale in (0.02, 50.0):
            x = v * scale
            images = [plate(f"id{k}", scale, k, x, t) for k in (0, -45, 90, 180)]
            dx, _ = refine(x, t, images, scale, pitch=1.0 / 121.0)
            self.assertLess(float(np.max(np.linalg.norm(dx, axis=1))) / scale, 1.0e-6)
            # Fixed angles and directions. A single smooth bump in the
            # range image supplies the only evidence for a new feature.
            e = images[0]
            y, i = np.indices(e.z.shape)
            mask = np.exp(-((i - 103.0) ** 2 + (y - 104.0) ** 2) / (2.0 * 14.0**2))
            altered = replace(e, z=e.z + scale * 0.044 * mask)
            move, _ = refine(x, t, [altered], scale, pitch=1.0 / 121.0, depth=0.7)
            bump = (v[:, 2] > 0.5) & (np.hypot(*v[:, :2].T) < 0.074)
            self.assertGreater(float(np.mean(move[bump, 2])) / scale, 0.004)
            self.assertLess(float(np.max(abs(move[v[:, 2] < -0.4]))) / scale, 0.00001)


class TestImageDerivative(unittest.TestCase):
    def test_compressed_system_includes_shift_of_sampled_normal(self):
        from depth.shell.normal_jacobian import derivative
        from variational import moments, assemble

        v, t = barrel(12, 6)
        v = v.astype("f")
        rng = np.random.default_rng(42)
        axes = rng.normal(size=v.shape).astype("f")
        _, area, operators = derivative(v, t, axes)
        h = rng.normal(size=len(v))
        stats = np.zeros((len(v), 9))
        expected = np.zeros(len(v))
        for _ in range(3):
            g, d = rng.normal(size=(2, *v.shape))
            w, ray, gap, p = rng.random(size=(4, len(v)))
            stats += moments(g, d, w, ray, gap, p)
            for k, op in enumerate(operators):
                r = w * ((op @ h) + g[:, k] * h - d[:, k])
                expected += (op.T @ (area * r)) + area * g[:, k] * r
            expected += area * p * ray * (ray * h - gap)
        # A unit normalisation floor above the sum of all row weights.
        M, b = assemble(v, t, axes, stats, floor=3.0)
        np.testing.assert_allclose(3.0 * (M @ h - b), expected, atol=2.0e-5)

    def test_moving_shape_and_cam_names_at_two_scales(self):
        from variational import refine as fit

        v, t = barrel()
        norms = []
        for scale in [0.02, 50.0]:
            x = scale * v
            ims = [plate(f"id{k}", scale, k, x, t) for k in range(0, 360, 45)]
            kw = dict(pitch=1.0 / 121.0, rim=4.0, gap=1.0, turn=0.5)
            dx, _ = fit(x, t, ims, scale, **kw)
            self.assertLess(float(np.max(abs(dx))) / scale, 1.0e-6)
            test = x.copy()
            test[:, 2] += (
                0.04
                * scale
                * np.exp(-np.sum((v - [0.0, 0.0, 0.61]) ** 2, axis=1) / 0.021)
            )
            step, _ = fit(test, t, ims, scale, **kw)
            ratio = np.linalg.norm(test + step - x) / np.linalg.norm(test - x)
            self.assertLess(ratio, 0.85)
            norms.append(ratio)
        self.assertAlmostEqual(*norms, places=4)
