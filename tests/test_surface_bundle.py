"""Motion, sampling and local acceptance on surfaces with known answers."""

import unittest
import numpy as np
from tests.test_surface_finish import barrel, plate
from bundle import coordinates, fit, stencil
from local_review import compare


class TestDisplacement(unittest.TestCase):
    def test_derivatives_and_seam_continuity(self):
        points = np.array([[0.23, 0.25, -0.37], [0.5, 0.5, 0.5], [1.5, -1.5, 2.5]])
        _, _, (basis, *derivatives) = stencil(points)
        np.testing.assert_allclose(basis.sum(1), 1.0, atol=2.0e-7)
        for i, d in enumerate(derivatives):
            np.testing.assert_allclose(d.sum(1), 0.0, atol=1.0e-6)

            # Knot labels jump at half integers. Differentiate the
            # reconstructed scalar field, not the changing indices.
            def response(q):
                c, offsets, w = stencil(q)
                return (
                    w[0] * np.cos((c[:, None] + offsets) @ np.array([0.4, 0.1, 0.8]))
                ).sum(1)

            c, offsets, _ = stencil(points)
            gradient = (
                d * np.cos((c[:, None] + offsets) @ np.array([0.4, 0.1, 0.8]))
            ).sum(1)
            step = np.eye(3)[i] * 0.0004
            np.testing.assert_allclose(
                gradient,
                (response(points + step) - response(points - step)) / 0.0008,
                atol=0.0004,
            )

    def test_grid_extension_does_not_wrap_between_rows(self):
        points = np.zeros((1, 3))
        basis, _, apply = coordinates(points)
        for width in (1, 3):
            values = np.ones((basis[0].shape[1], width))
            v = np.array([[0, 0, 0], [0, -1, 5], [1, -5, 0]], dtype=float)
            np.testing.assert_array_equal(
                apply(values, v), np.broadcast_to([[1.0], [0.0], [0.0]], (3, width))
            )

    def test_rotation_projection_and_turn_guard_on_an_unlabelled_shape(self):
        from curvature import relax
        from relief_field import recover
        from depth.shell.surface import normals

        v, t = barrel(104, 48)
        goal = v.copy()
        local = np.exp(-((v[:, 0] - 0.05) ** 2 + (v[:, 1] + 0.09) ** 2) / 0.022) * (
            v[:, 2] > 0.0
        )
        goal[:, 2] += 0.034 * local
        views = [plate(str(a), 1.0, a, goal, t) for a in range(0, 360, 45)]
        for op, opts in [(relax, {}), (recover, dict(rotations={}, compatible=0.23))]:
            move, _ = op(goal, t, views, 1.0, **opts)
            self.assertLess(float(abs(move).max()), 2.0e-5)
        move, _ = recover(
            v,
            t,
            views,
            1.0,
            rotations={"turn": 1.2},
            reach=0.16,
            pitch=0.007,
            clip=0.06,
        )
        before = normals(v, t) - normals(goal, t)
        after = normals(v + move, t) - normals(goal, t)
        self.assertLess(
            np.linalg.norm(after[local > 0.3]),
            0.82 * np.linalg.norm(before[local > 0.3]),
        )
        self.assertGreater(float(move[local.argmax(), 2]), 0.006)

    def test_exact_input_and_unmeasured_other_side(self):
        v, t = barrel()
        images = [plate(str(a), 1.0, a, v, t) for a in [0, -45, -90, 90, 180]]
        dx, metrics = fit(v, t, images, 1.0, pitch=0.007)
        self.assertGreater(metrics["samples"], 0)
        self.assertLess(float(abs(dx).max()), 1.0e-7)

    def test_oriented_turn_moves_a_fold_once_and_respects_scale(self):
        # The same bounded rise in a shell, displaced in depth, observed
        # through two perpendicular cameras and an oblique.
        v, t = barrel(132, 64)

        def folded(center):
            x, y, z = v.T
            w = ((z - center) / 0.065) ** 2 + ((y + 0.13) / 0.16) ** 2
            q = v.copy()
            q[:, 0] += 0.084 * np.exp(-0.5 * w) * (x > 0)
            return q

        ref, model = folded(0.11), folded(0.034)
        for span in (1.0, 62.5):
            sensors = [plate(str(a), span, a, ref * span, t) for a in (0, -45, -90)]
            params = dict(
                pitch=0.008,
                lines=1.6,
                angle=0.0,
                rim=0.0,
                depth=0.0,
                spacing=0.125,
                step=0.054,
                lock=True,
                limit=0.116,
            )
            stable, _ = fit(ref * span, t, sensors, span, **params)
            self.assertLess(float(abs(stable / span).max()), 0.00005)
            move, _ = fit(model * span, t, sensors, span, **params)
            near = (
                (model[:, 0] > 0.60)
                & (abs(model[:, 1] + 0.13) < 0.07)
                & (abs(model[:, 2] - 0.034) < 0.06)
            )
            self.assertGreater(float(np.median(move[near, 2]) / span), 0.025)
            np.testing.assert_array_equal(move[:, :2], np.zeros_like(move[:, :2]))
            if span == 1.0:
                first = move
            else:
                np.testing.assert_allclose(move / span, first, atol=0.0002)

    def test_depth_change_under_locked_front_has_no_xy_drift(self):
        v, t = barrel()
        source = [plate(str(a), 1.0, a, v, t) for a in [0, -45, -90, -135, 180, 90]]
        target = v.copy()
        target[:, 2] += 0.04 * np.exp(
            -np.sum((v - [0.53, 0.1, -0.2]) ** 2, axis=1) / (2 * 0.105**2)
        )
        move, _ = fit(
            target, t, source, 1.0, pitch=0.007, step=0.034, spacing=0.102, lock=True
        )
        self.assertLess(
            np.linalg.norm(target + move - v), 0.73 * np.linalg.norm(target - v)
        )
        np.testing.assert_array_equal(move[:, :2], np.zeros_like(move[:, :2]))

    def test_contradictory_observations_do_not_create_a_copy(self):
        v, t = barrel()
        from dataclasses import replace

        p = plate("side", 1.0, -90, v, t)
        noisy = [replace(p, z=p.z + dz) for dz in (0.042, -0.042)]
        dx, _ = fit(v, t, noisy, 1.0, pitch=0.007, front=1.0, oblique=1.0, back=1.0)
        self.assertLess(float(abs(dx).max()), 1.0e-6)

    def test_extra_unsupported_bump_recovers_at_different_scales(self):
        v, t = barrel()
        delta = (
            np.array([0.04, 0.0, 0.0])
            * np.exp(-np.sum((v - [0.53, 0.1, -0.2]) ** 2, 1) / (2 * 0.105**2))[:, None]
        )
        responses = []
        for scale in [0.02, 1.0, 120.0]:
            x = (v + delta) * scale
            images = [
                plate(str(a), scale, a, v * scale, t)
                for a in [0, -45, -90, -135, 180, 90]
            ]
            dx, _ = fit(x, t, images, scale, pitch=0.007, step=0.034, spacing=0.102)
            self.assertLess(
                np.linalg.norm(dx / scale + delta), 0.6 * np.linalg.norm(delta)
            )
            self.assertLess(dx[delta[:, 0].argmax(), 0] / scale, -0.018)
            responses.append(dx / scale)
        for q in responses[1:]:
            np.testing.assert_allclose(q, responses[0], atol=0.0004)


class TestDifferenceReview(unittest.TestCase):
    def test_thin_new_ridge_cant_hide_in_a_median_or_removed_pixels(self):
        mask = np.ones((100, 100), bool)
        n = np.zeros((100, 100, 3), "f")
        n[:, :, 2] = 1.0
        z = np.zeros(mask.shape, "f")
        actual = n.copy()
        actual[25:75, 41:44] = [0.8, 0.0, 0.6]
        visible = mask.copy()
        focus = {}

        def measure():
            return compare(
                type("Camera", (), {"scale": 50.0}),
                n,
                z,
                mask,
                mask,
                mask,
                actual,
                z,
                visible,
                1.0,
                {"all": (0, 0, 100, 100)},
                depth_limit=0.1,
                angle_limit=10.0,
                focus=focus,
            )["all"]

        report = measure()
        self.assertEqual(report["normal"]["absoluteP50P95"], [0.0, 0.0])
        self.assertGreater(len(focus["ridges"]), 0)
        self.assertEqual(focus["flattened"], [])
        self.assertTrue(all(r["events"] > 0 for r in focus["ridges"]))
        self.assertTrue(all(r["measured"] <= r["supplied"] for r in focus["ridges"]))
        self.assertGreater(report["turns"]["extraAreaPx"], 100)
        self.assertEqual(report["turns"]["lostAreaPx"], 0)
        x, y, w, h = report["turns"]["extraPeak"]["box"]
        self.assertLessEqual(x, 41)
        self.assertGreater(x + w, 42)
        visible[25:75, 41:44] = False
        second = measure()
        self.assertEqual(report["normal"]["fraction"], second["normal"]["fraction"])
        self.assertEqual(second["normal"]["missing"], 150)
        self.assertEqual(focus["ridges"], [])
        from turn_compare import paired

        data = dict(
            person="sample",
            stage=10,
            export="a",
            sheet="one",
            calibration="fixed",
            span=1.0,
            turnStepMm=0.024,
            patchRadiusMm=0.08,
        )
        a, b = [
            dict(
                data,
                views={
                    "camera": dict(
                        native="same",
                        regions={"all": row},
                        limits=[0.1, 10.0],
                        spanPx=50.0,
                    )
                },
            )
            for row in (report, second)
        ]
        item = next(paired(a, b))
        earlier = dict(a, stage=9, solver="one")
        later = dict(b, stage=10, solver="one")
        self.assertEqual(next(paired(earlier, later, consecutive=True)), item)
        with self.assertRaisesRegex(ValueError, "stage"):
            next(paired(earlier, later))
        with self.assertRaisesRegex(ValueError, "solver"):
            next(paired(earlier, dict(later, solver="other"), consecutive=True))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            next(paired(dict(earlier, stage=8), later, consecutive=True))
        self.assertLessEqual(item["turnWithinAfter"], item["turnWithinBefore"])
        b["views"]["camera"]["limits"][0] += 0.4
        with self.assertRaisesRegex(ValueError, "tolerances"):
            next(paired(a, b))
        with self.assertRaisesRegex(ValueError, "calibration"):
            next(paired(a, {**b, "calibration": "unlocked"}))
        self.assertGreater(second["turns"]["missing"], 150)


class TestTransport(unittest.TestCase):
    def test_complementary_motion_moves_two_layers_together(self):
        from transport import solve

        # The first camera knows width, the other knows projection.
        # Neither sees the return side of a fold two samples behind.
        y, x = np.mgrid[-6:7, -6:7]
        p = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]) * 0.01
        v = np.concatenate([p, p - [0.0, 0.0, 0.02]])
        rows = np.array(
            [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]
        )
        a = np.repeat(rows, len(p), axis=0)
        q = np.concatenate([p, p])
        desired = np.array([0.01, -0.003, 0.014])
        w = np.full((len(q), 2), 0.0001)
        for scale in [1.0, 62.5]:

            def motion(j, b, weights):
                return (
                    solve(
                        v * scale,
                        q * scale,
                        j,
                        b * scale,
                        weights * scale**2,
                        sigma=0.04 * scale,
                        ridge=0.00001,
                        limit=1.0 * scale,
                    )
                    / scale
                )

            r = motion(a, a @ desired, w)
            np.testing.assert_allclose(
                r, np.broadcast_to(desired, r.shape), atol=0.00002
            )
            np.testing.assert_allclose(motion(a, np.zeros_like(w), w), 0.0)
            # Suppressing one camera cannot turn its motion into a range vote.
            partial = w.copy()
            partial[len(p) :] = 0.0
            flat = motion(a, a @ desired, partial)
            np.testing.assert_allclose(flat[:, :2], r[:, :2], atol=0.00002)
            np.testing.assert_allclose(flat[:, 2], 0.0)
            np.testing.assert_allclose(motion(a, a @ desired, 0 * w), 0.0)


class TestVolumePreservation(unittest.TestCase):
    def test_smoothing_removes_the_step_without_thinning_the_limb(self):
        from volume_condition import local_level

        i, j, k = np.indices((53, 53, 53), dtype=float) - 26.0
        # A plain round cylinder with one short band at a different radius.
        target = 7.0 + 1.5 * (abs(k) < 1.9)
        occ = np.float32(i * i + j * j < target**2)

        def contour(field):
            a = field[26:, 26, 11:42]
            top = np.argmax(a > 0, axis=0)
            s = np.arange(len(top))
            return top - a[top, s] / (a[top, s] - a[top - 1, s])

        raw = contour(0.5 - occ)
        rough = contour(local_level(occ, 2.4, passes=0))
        smooth = contour(local_level(occ, 2.4))
        self.assertLess(np.abs(np.diff(smooth)).max(), 0.4 * np.abs(np.diff(raw)).max())
        self.assertLess(
            abs(smooth.mean() - np.sqrt(occ[:, :, 11:42].sum() / 31.0 / np.pi)),
            abs(rough.mean() - np.sqrt(occ[:, :, 11:42].sum() / 31.0 / np.pi)) * 0.5,
        )
        with self.assertRaises(ValueError):
            local_level(occ, 0.0)


class TestWidth(unittest.TestCase):
    def test_move_along_side_rays_to_recover_width(self):
        from project_width import adjust

        v, t = barrel()
        for scale in [1.0, 62.5]:
            sensors = [
                plate(str(a), scale, a, v * scale, t) for a in (0, -45, -85, 86, 180)
            ]
            start = v * scale * np.array([0.94, 1.0, 1.0])
            opts = dict(pitch=1.0 / 121.0, lift=0.0)
            dx, check = adjust(start, t, sensors, scale, **opts)
            self.assertLess(
                np.linalg.norm(start + dx - v * scale),
                np.linalg.norm(start - v * scale),
            )
            for sign, e in [(1, sensors[2]), (-1, sensors[3])]:
                sel = v[:, 0] * sign > 0.38
                np.testing.assert_allclose(
                    e.camera.project(start[sel])[:, :2],
                    e.camera.project((start + dx)[sel])[:, :2],
                    atol=2.0e-4,
                )
            zero, _ = adjust(v * scale, t, sensors, scale, **opts)
            np.testing.assert_allclose(zero, 0.0, atol=0.00002 * scale)


class TestMaterialPoints(unittest.TestCase):
    def test_patch_translation_and_stationary_control(self):
        from material_fit import matches
        from depth.shell.match import grid
        from base import unit
        import cv2

        cv2.setNumThreads(1)
        for size in (72, 160):
            valid = np.ones((size, size), bool)
            p = grid(valid.shape)

            def surface(x0):
                r = (p / size - [x0, 0.5]) / 0.093
                f = np.exp(-np.sum(r**2, axis=2))
                return np.float32(
                    unit(np.dstack((2 * r * f[:, :, None], np.ones_like(f))))
                )

            a = surface(0.45)
            b = surface(0.495)
            origin, weights = matches(a, a, valid, valid, size)
            np.testing.assert_array_equal(origin, p)
            np.testing.assert_allclose(weights, 1.0)
            projected, support = matches(a, b, valid, valid, size)
            central = np.linalg.norm(p / size - [0.45, 0.5], axis=2) < 0.073
            self.assertGreater(float(np.min(support[central])), 0.68)
            flow = (projected - p)[central] / size
            np.testing.assert_allclose(
                np.median(flow, axis=0), [0.045, 0.0], atol=0.006
            )
            # Correspondences never update the source values.
            np.testing.assert_array_equal(a, surface(0.45))
            np.testing.assert_array_equal(b, surface(0.495))

    def test_empty_observation_cannot_create_motion(self):
        from material_fit import matches
        from depth.shell.match import grid

        seen = np.ones((54, 58), bool)
        n = np.zeros((*seen.shape, 3), "f")
        n[:, :, 2] = 1.0
        p, support = matches(n, n * 0.0, seen, ~seen, 55)
        np.testing.assert_array_equal(p, grid(seen.shape))
        self.assertFalse(support.any())


class TestOccludedVolume(unittest.TestCase):
    def test_depth_jump_supplies_a_lateral_exit_and_preserves_a_hidden_layer(self):
        from visibility_fit import distance

        for scale in (0.01, 1.0, 82.0):
            z = np.zeros((80, 100))
            z[:, :45] = 16 * scale
            rays = np.array(
                [[45.5, 20, 10.0], [88.3, 25.9, 10.0], [40, 24, 5.0], [18, 10, 16.0]]
            )
            rays[:, 2] *= scale
            visible = np.ones_like(z, dtype=bool)
            actual = distance(rays, z, visible, scale, 1.0)
            np.testing.assert_allclose(
                actual[:, :2],
                [[44.5, 20], [88.3, 25.9], [40, 24], [18, 10]],
                atol=1.0e-6,
            )
            np.testing.assert_allclose(
                actual[:, 2] / scale, [10.0, 0.0, 5.0, 16.0], atol=1.0e-6
            )
            visible[:, :45] = False
            isolated = distance(rays[:2], z, visible, scale, 1.0)
            np.testing.assert_allclose(isolated[:, 2], 0.0)
            with self.assertRaises(ValueError):
                distance(rays, z, visible, scale, 1.0)

    def test_no_motion_on_identical_exposures(self):
        import visibility_fit

        v, t = barrel()
        for scale in (0.25, 44.0):
            x = v * scale
            captures = [plate(str(a), scale, a, x, t) for a in (0, 90, 135, 180)]
            dx, rows = visibility_fit.refine(
                x, t, captures, scale, pitch=1.0 / 121.0, slack=0.045
            )
            self.assertTrue(len(rows) == 4)
            self.assertLess(float(np.max(np.linalg.norm(dx, axis=1))) / scale, 0.003)


class TestRangeBalance(unittest.TestCase):
    def test_signed_ray_derivative_is_invariant_to_surface_parameterisation(self):
        from ray_balance import range_rows

        ray = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.08, 0.1, 1.0]])
        n = np.array([[0.6, 0.0, 0.8], [0.8, 0.0, -0.6], [0.6, 0.0, 0.8]])
        residual = np.array([-2.0, 2.0, 0.0])
        a, b, w = range_rows(n, ray, residual, 80.0, robust=0.05, incidence=0.25)
        np.testing.assert_allclose((a * ray).sum(1)[[0, 2]], 1.0)
        self.assertEqual(w[1], 0.0)
        self.assertEqual(b[2], 0.0)
        self.assertGreater(w[0], 0.0)
        self.assertLess(b[0], 0.0)

    def test_renders_are_fixed_points_across_scale_and_view_names(self):
        from depth.shell.surface import normals
        from ray_balance import refine

        v, tri = barrel()
        for scale in (0.02, 52.0):
            x = v * scale
            images = [plate(f"camera_{a}", scale, a, x, tri) for a in range(0, 360, 45)]
            dx, report = refine(x, tri, images, scale, pitch=1.0 / 121.0)
            self.assertEqual(len(report["samples"]), 8)
            self.assertLess(np.linalg.norm(dx, axis=1).max() / scale, 1.0e-6)
            # A range change on the same pixel grid must influence the
            # geometry, even with no change in projected feature location.
            from dataclasses import replace

            changed = [replace(e, z=e.z + scale * 0.035) for e in images]
            force, _ = refine(x, tri, changed, scale, pitch=1.0 / 121.0, rim=0.0)
            projection = np.sum(normals(x, tri) * force, axis=1)
            self.assertGreater(float(np.median(projection)) / scale, 0.003)
