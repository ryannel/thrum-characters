"""On an exactly reproducible image, do not lose an occupied sample."""

import unittest
import numpy as np
from tests.test_surface_rim_transport import patch, scene
from preserve_hits import witnesses, render, protect


class RayBounds(unittest.TestCase):
    def test_owner_of_first_hit(self):
        old = np.array([4, -1, 5, -1, 2, -1])
        new = np.array([-1, 6, -1, 8, 3, -1])
        mask = np.array([True, True, False, False, True, True])
        ids, report = witnesses(old, new, mask)
        np.testing.assert_array_equal(ids, [4, 8])
        self.assertEqual(report, dict(lost=1, added=1, spill=1, withdrawn=1))
        np.testing.assert_array_equal(witnesses(old, new, mask, spill=False)[0], [4])
        with self.assertRaises(ValueError):
            witnesses(old[1:], new, mask)

    def test_preserve_correct_pixels_at_three_scales(self):
        for size in (0.03, 1.0, 62.5):
            scale = size / 30
            v, t, n, e = scene(0, scale=scale)
            wrong = np.zeros_like(v)
            wrong[n:, 0] = 3.0 * scale
            wrong[:n, 2] = scale
            dx, data = protect(v, t, wrong, [e], size, passes=5)
            self.assertEqual(data["iterations"][0]["views"]["single"]["lost"], 720)
            self.assertEqual(data["uncorrected"], 0)
            np.testing.assert_array_equal(render(v + dx, t, e) >= 0, e.domain)
            # A different layer lies across a gap in space. Its proposed
            # depth update is unobservable and must pass unchanged.
            np.testing.assert_array_equal(wrong[:n], dx[:n])
            self.assertGreater(dx[n + (len(v) - n) // 2, 0], 0.0)

    def test_correct_alignment_does_not_get_weakened(self):
        v, t, n, e = scene(0)
        v[n:, 0] += 2
        desired = np.zeros_like(v)
        desired[n:, 0] = -2
        kept, data = protect(v, t, desired, [e], 30.0)
        np.testing.assert_array_equal(desired, kept)
        self.assertEqual(data["uncorrected"], 0)
        self.assertEqual(data["iterations"][0]["views"]["single"]["added"], 480)

    def test_wrong_inputs_fail(self):
        v, t = patch(5, 0)
        with self.assertRaises(ValueError):
            protect(v, t, np.zeros_like(v), [], 1.0)

    def test_equal_counts_can_hide_a_loss(self):
        from ray_changes import count

        a = dict(hit=np.array([[True, False], [True, True]]))
        b = dict(hit=np.array([[False, True], [True, True]]))
        self.assertEqual(
            count(a, b), dict(hitBefore=3, hitAfter=3, hitLost=1, hitGained=1)
        )
        for bad in [
            dict(hit=b["hit"].T[:1]),
            dict(hit=b["hit"].astype("i")),
            dict(replaced=b["hit"]),
        ]:
            with self.assertRaises(ValueError):
                count(a, bad)

    def test_single_witness_leaves_depth_free(self):
        for size in (0.03, 1.0, 62.5):
            scale = size / 30
            v, t, n, e = scene(0, scale=scale)
            desired = np.zeros_like(v)
            desired[n:, 0] = 3 * scale
            desired[:, 2] = 2 * scale
            dx, data = protect(v, t, desired, [e], size, passes=6, directional=True)
            np.testing.assert_array_equal(render(v + dx, t, e) >= 0, e.domain)
            self.assertEqual(data["uncorrected"], 0)
            np.testing.assert_allclose(dx[:, 2], desired[:, 2], rtol=1.0e-6)
            self.assertGreater(float(dx[n:, 0].max()), 0.0)
            np.testing.assert_array_equal(dx[:n], desired[:n])

    def test_intersect_witnesses_without_depending_on_camera_order(self):
        from dataclasses import replace
        from depth.camera import Camera
        from depth.section import Sensor
        from preserve_hits import constrain

        v, t, n, e = scene(0.0)
        v = v.astype("d")
        desired = np.tile([1.0, -0.6, 1.3], (len(v), 1))
        a = np.zeros(len(v), bool)
        a[0] = True
        a[-1] = True
        x = Sensor(
            e.camera.R, e.camera.scale, e.camera.offset, [82.3, 75.1], 0.005, 1.18
        )
        y = Camera([[0, 0, -1], [0, 1, 0], [1, 0, 0]], 2.0, [80, 80, 0])
        b = np.zeros_like(a)
        b[0] = True
        exposures = [replace(e, camera=x), replace(e, camera=y, name="other")]
        out = constrain(v, t, desired, exposures, [a, b], 5.0)
        np.testing.assert_array_equal(out[0], 0.0)
        np.testing.assert_allclose(
            x.project(v[a] + out[a])[:, :2], x.project(v[a])[:, :2], atol=1e-10
        )
        self.assertGreater(np.linalg.norm(out[-1]), 0.5)
        np.testing.assert_array_equal(out[n // 2], desired[n // 2])
        rev = constrain(v, t, desired, exposures[::-1], [b, a], 5.0)
        np.testing.assert_allclose(out, rev, atol=1.0e-10)
        # Repeated cameras do not constrain the remaining degree of freedom.
        q = constrain(v, t, desired, [e, replace(e, name="repeat")], [a, a], 5.0)
        np.testing.assert_allclose(
            q[a], np.broadcast_to([0, 0, 1.3], (2, 3)), atol=1.0e-10
        )

    def test_exact_pins_inside_a_coupled_solve(self):
        from preserve_hits import fixed_solve
        from scipy import sparse

        H = sparse.diags(
            [[-1, -1], [2, 2, 2], [-1, -1]],
            [-1, 0, 1],
            shape=(3, 3),
            format="csr",
            dtype=float,
        )
        b = np.array([0.0, 0.0, 1.0])
        pins = np.array([False, True, False])
        h, res = fixed_solve(H, b, pins, 32)
        np.testing.assert_allclose(h, [0.0, 0.0, 0.5])
        self.assertLess(res, 1.0e-10)
        holds = np.ones_like(pins)
        h, res = fixed_solve(H, b, holds, 32)
        np.testing.assert_array_equal(h, 0.0)
        np.testing.assert_allclose(fixed_solve(H, b, ~holds, 32)[0], [0.25, 0.5, 0.75])

    def test_visibility_solve_reprojects_on_every_pass(self):
        from preserve_hits import constrained
        from scipy import sparse

        v, t, n, e = scene(0.0)
        axis = np.zeros_like(v)
        axis[:, 0] = 1.0
        b = np.full(len(v), 3.0)
        proposal, stats = constrained(
            v,
            t,
            [e],
            axis,
            sparse.eye(len(v), format="csr"),
            b,
            cap=6.0,
            sweeps=10,
            gain=1.0,
            passes=10,
        )
        self.assertGreater(stats["iterations"][0]["lost"], 0)
        self.assertEqual(stats["iterations"][-1]["lost"], 0)
        self.assertEqual(stats["iterations"][-1]["spill"], 0)
        np.testing.assert_array_equal(render(v + proposal, t, e) >= 0, e.domain)
        self.assertGreater(proposal[0, 0], 2.7)

    def test_spill_traces_the_visible_layer(self):
        from spill_trace import locations

        v, t, n, e = scene(0.0)
        q = e.camera.project(v)
        from depth.section import raster_camera

        f, _, z = raster_camera(
            e.camera, np.float32(q), t, 161, 161, exterior_only=True
        )
        measured = e.domain.copy()
        measured[75:85, 73:83] = False
        measured[30:34, 31:40] = False
        areas = list(
            locations(e.camera, f, z, measured, np.flatnonzero(t[:, 0] >= n)[0])
        )
        self.assertEqual(
            [(a["skin"], a["inferred"]) for a in areas], [(100, 0), (0, 36)]
        )
        np.testing.assert_allclose([a["Z50"] for a in areas], [10, 0], atol=1.0e-5)
        with self.assertRaises(ValueError):
            list(locations(e.camera, f, z, measured[:-1], 5))
