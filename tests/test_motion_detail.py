import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "pipeline"))
from inspection.coherence import translation
from inspection.detail import metric, measure
from inspection.measure import Reading
from inspection.projection import unit
from inspection.plane import Plane
from harness.stage import Lens
from harness.normal_relief import screened, residual
from harness.material_relief import chart, pixel, SIZE
from harness.portrait_transfer import Sensor, motion_registration


class FineDetail(unittest.TestCase):
    def setUp(self):
        step = 0.2
        y, x = np.mgrid[-18:18:180j, -22:22:220j].astype("f")
        h = 0.19 * np.cos(y * 1.14 + 0.5 * np.sin(0.13 * x))
        slope = np.gradient(h, step)
        n = unit(np.stack([-slope[1], slope[0], np.ones_like(h)], -1))
        flat = np.zeros_like(n)
        flat[..., 2] = 1.0
        mask = np.ones_like(h, dtype=bool)
        self.n = n
        self.h = h
        self.zero = flat
        self.ref = Reading(flat, np.zeros_like(h), mask, step)
        self.crease = Reading(n, h, mask, step)
        self.id_mask = mask
        rgb = np.full((*h.shape, 3), 138, "B")
        self.pair = SimpleNamespace(
            reference=[(self.ref, self.crease)] * 2,
            rest=rgb,
            live=rgb.copy(),
            plane=Plane(np.array([109.5, 89.5]), step, (220, 180), step),
            row=dict(residual_px=[0.3], pitch=step),
            camera=Lens(
                np.array([220, 180]),
                np.eye(3),
                np.zeros(3),
                5.0,
                np.array([109.5, 89.5]),
                0.0,
            ),
        )

        def scene(obs):
            return SimpleNamespace(
                normal=obs.normal, depth=obs.z, part=obs.valid.astype("B")
            )

        self.base = scene(self.ref)
        self.pose = scene(self.crease)

    def test_cross_view_diagnostic_keeps_unshifted_score(self):
        p = np.random.default_rng(23).normal(size=(155, 145, 3)).astype("f")
        valid = np.ones(p.shape[:2], dtype=bool)
        zone = valid.copy()
        zone[:20] = zone[-15:] = False
        zone[:, :20] = zone[:, -25:] = False
        for field in [p, p[:, :, 0]]:
            moved = np.roll(field, (7, -9), (0, 1))
            s = translation(field, moved, valid, zone, 0.27)
            self.assertEqual(s["status"], "offset")
            self.assertAlmostEqual(s["test_shifted"], 1.0)
            self.assertLess(s["exact"], 0.1)
            self.assertEqual(s["dx_mm"], -2.43)
            self.assertEqual(s["dy_mm"], 1.89)
            same = translation(field, field, valid, zone, 0.27)
            self.assertEqual(same["status"], "consistent")
            self.assertAlmostEqual(same["exact"], 1.0)
            hidden = translation(field, moved, ~valid, zone, 0.27)
            self.assertEqual(hidden["status"], "insufficient")

    def test_shift_cannot_use_an_erased_signal(self):
        a = np.zeros((80, 80), "f")
        m = np.ones_like(a, dtype=bool)
        self.assertEqual(translation(a, a, m, m, 0.3)["status"], "weak")
        with self.assertRaises(ValueError):
            translation(a, a, m, m, -0.3)

    def test_signed_phase_direction_and_missing_motion(self):
        x = np.linspace(0, 8 * np.pi, 2048)
        f = np.c_[np.sin(x), np.cos(x)] * 3.0
        for value, expected in [
            (f, "close"),
            (-f, "opposed"),
            (np.roll(f, 128, axis=0), "misdirected"),
            (0.5 * f, "weak_motion"),
            (2.0 * f, "excess"),
            (0.0 * f, "missing"),
        ]:
            score = metric(f, value, f * 0.05, 0.8)
            self.assertEqual(score["status"], expected)
        self.assertEqual(metric(f, f, f * 1.31, 0.8)["status"], "weak")
        with self.assertRaises(ValueError):
            metric(f, f[:19], f, 0.8)

    def test_bandwidth_and_hidden_pixels(self):
        a, b = self.base, self.pose
        observed = measure(self.pair, [a, b])
        q = observed.report(self.id_mask)
        self.assertEqual(q["status"], "close")
        self.assertGreater(q["depth_agreement"], 0.95)
        self.assertEqual(
            measure(self.pair, [a, a]).report(self.id_mask)["status"], "missing"
        )
        b.part[:] = 3
        self.assertEqual(
            measure(self.pair, [a, b]).report(self.id_mask)["status"], "insufficient"
        )
        with self.assertRaises(ValueError):
            measure(self.pair, [a, b], scale=0.05)

    def test_brightness_cannot_supply_a_deformation(self):
        self.pair.live[20:35] = 24
        self.pair.reference = [(self.ref, self.ref)] * 2
        state = measure(self.pair, [self.base, self.base])
        q = state.report(self.id_mask)
        self.assertEqual(q["status"], "weak")
        self.assertTrue(q["image_increase"])
        signal, confidence = residual(self.pair, [self.base, self.base])
        self.assertEqual(abs(signal).max(), 0.0)
        self.assertGreater(confidence.mean(), 0.7)

    def test_shifted_camera_and_weak_mirror(self):
        self.pair.row["residual_px"] = [18.0]
        q = measure(self.pair, [self.base, self.pose]).report(self.id_mask)
        self.assertEqual(q["status"], "weak")
        self.assertTrue(q["phase_uncertain"])
        self.pair.row["residual_px"] = [0.25]
        self.pair.reference[1] = (self.ref, self.ref)
        q = measure(self.pair, [self.base, self.base]).report(self.id_mask)
        self.assertEqual(q["status"], "weak")

    def test_additive_depth_bias_cannot_create_a_crease(self):
        a = measure(self.pair, [self.base, self.pose])
        self.crease.z = self.crease.z + 27.0
        b = measure(self.pair, [self.base, self.pose])
        np.testing.assert_allclose(a.points, b.points, atol=0.006)
        np.testing.assert_array_equal(a.direct, b.direct)

    def test_rotated_normal_phase(self):
        # The two signatures are distinguishable even at equal RMS.
        base = self.base
        y = np.cross(self.n, [0.0, 0.0, 1.0])
        y[..., 2] = self.n[..., 2]
        test = SimpleNamespace(normal=y.astype("f"), depth=self.h, part=self.pose.part)
        q = measure(self.pair, [base, test]).report(self.id_mask)
        self.assertEqual(q["status"], "misdirected")

    def test_integration_has_the_expected_sign_and_zero_for_a_match(self):
        a, b = self.base, self.pose
        h, _ = residual(self.pair, [a, a])
        self.assertGreater(np.corrcoef(h.ravel(), self.h.ravel())[0, 1], 0.97)
        self.assertLessEqual(abs(h).max(), 0.52)
        exact, _ = residual(self.pair, [a, b])
        self.assertLess(abs(exact).max(), 0.00001)
        with self.assertRaises(ValueError):
            screened(h, 0.2, 2.0)

    def test_screened_normal_equations(self):
        # Check independently by applying the finite-difference normal matrix.
        rng = np.random.default_rng(42)
        s = rng.normal(size=(11, 13, 2))
        step = 0.27
        radius = 1.44
        h = screened(s, step, radius)
        e = h / (radius**2)
        for k in (0, 1):
            t = h if k == 0 else h.T
            a = s[..., k] if k == 0 else s[..., k].T
            g = e if k == 0 else e.T
            r = (np.diff(t, axis=1) / step - 0.5 * (a[:, 1:] + a[:, :-1])) / step
            g[:, :-1] -= r
            g[:, 1:] += r
        self.assertLess(abs(e).max(), 1.0e-10)
        self.assertLess(abs(h.mean()), 1.0e-9)

    def test_material_direction_and_outer_surface(self):
        p = np.array(
            [[0.0, 0.0, 0.0], [38.0, 18.0, 0.0], [-38.0, 18.0, 0.0], [0.0, 0.0, -187.0]]
        )
        uv, w = chart(p, np.zeros(3))
        q = pixel(uv)
        self.assertAlmostEqual(q[0, 0], (SIZE[0] - 1) * 0.5)
        self.assertGreater(q[1, 0], q[2, 0])
        self.assertLess(q[1, 1], q[0, 1])
        self.assertEqual(w[-1], 0.0)
        self.assertGreater(w[0], 0.9)

    def test_camera_is_independent_of_smile_and_brow(self):
        rng = np.random.default_rng(901)
        a = rng.uniform(100.0, 520.0, size=(478, 2))
        a[[468, 473]] = [[211.0, 304.0], [389.0, 304.0]]
        b = a + [12.0, -8.0]
        b[[10, 13, 14, 61, 291, 336, 107]] += [-14.0, 37.0]
        sensor = lambda marks, yaw: Sensor((600, 700), marks, np.array([yaw, 0.0, 0.0]))
        reg = motion_registration(sensor(a, 0.0), sensor(b, 0.0), 0.35)
        self.assertIsNone(reg["rejected"])
        self.assertLess(reg["residual_px"][1], 1.0e-6)
        np.testing.assert_allclose(
            np.array(reg["marks"])[61] - a[61], [-14.0, 37.0], atol=1.0e-5
        )
        self.assertTrue(
            motion_registration(sensor(a, 0.0), sensor(b, 9.0), 0.35)["rejected"]
        )


if __name__ == "__main__":
    unittest.main()
