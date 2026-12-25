"""Lid mechanism, observation and transfer checks with no Blender assets."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.lid_arc import Follow
from harness.tarsus import tether
from harness.eyelid_fit import central, curve, fit, pack, changed


def fixture():
    outer = np.arange(12 * 28).reshape(12, 28)
    inner = np.r_[outer[0:1], np.arange(12 * 28, 22 * 28).reshape(10, 28)]
    angle = np.linspace(-np.pi, np.pi, 28, endpoint=False)
    z = np.arange(22)
    d = np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]
    v = np.tile(d * [0.74, 0.34, 0] + [0.0, 0.0, 0.86], (22, 1))
    v[:, 2] += np.repeat(0.003 * z, 28)
    r = np.asarray([12.7, 11.9, 11.8])
    c = np.asarray([-31.0, 12.0, 24.0])
    return np.vstack([v * r + c, c + 45]), c, r, outer, inner


class Transfer(unittest.TestCase):
    def test_radius_anchors_and_falloff(self):
        v, c, r, u, d = fixture()
        disp = Follow().arc(v, c, r, u, d, pitch=18)
        self.assertAlmostEqual(float(np.abs(disp[u[:, [0, 13]]]).max()), 0.0)
        np.testing.assert_array_equal(disp[-1], 0.0)
        np.testing.assert_array_equal(disp[u[-1]], 0.0)
        np.testing.assert_array_equal(disp[d[-1]], 0.0)
        self.assertGreater(disp[u[0, 6], 1], disp[u[0, 20], 1])
        self.assertGreater(disp[u[0, 20], 1], 0.1)
        np.testing.assert_allclose(
            np.linalg.norm((v - c) / r, axis=1),
            np.linalg.norm((v + disp - c) / r, axis=1),
            atol=1.0e-12,
        )

    def test_paired_eyes_look_outward(self):
        v, c, r, u, d = fixture()
        fields = {
            "eyeLook" + k + s: np.zeros_like(v)
            for s in ("Left", "Right")
            for k in ("Out", "In", "Up", "Down")
        }
        for s in ("Left", "Right"):
            Follow().apply(fields, v, c, r, u, d, s)
        np.testing.assert_allclose(fields["eyeLookInLeft"], fields["eyeLookOutRight"])
        self.assertLess(fields["eyeLookOutRight"][u[0, 5], 0], 0.0)
        self.assertGreater(fields["eyeLookOutLeft"][u[0, 5], 0], 0.0)

    def test_invalid_rings_and_angles(self):
        v, c, r, u, d = fixture()
        with self.assertRaises(ValueError):
            Follow().arc(v, c, r, u, d, pitch=np.nan)
        with self.assertRaises(ValueError):
            Follow(lift=0.85)
        d[0] = d[0, ::-1]
        with self.assertRaises(ValueError):
            Follow().arc(v, c, r, u, d)
        with self.assertRaises(ValueError):
            tether(v, v, u, d, c, r)
        with self.assertRaises(ValueError):
            Follow().apply({}, v, c, r, u, d, "Front")

    def test_tether_changes_tangent_only(self):
        v, c, r, u, d = fixture()
        motion = np.zeros_like(v)
        motion[u[1:5], 1] = 1.0
        t = tether(v, motion, u, d, c, r, 0.5)
        self.assertGreater(t[d[0, 18], 1], 0.1)
        np.testing.assert_array_equal(t[d[6:]], motion[d[6:]])
        np.testing.assert_allclose(
            np.sum((t - motion) * (v - c) / r**2, axis=1), 0.0, atol=1.0e-12
        )
        np.testing.assert_array_equal(tether(v, motion, u, d, c, r, 0.0), motion)

    def test_tether_has_no_rigid_translation_of_its_own(self):
        v, c, r, u, d = fixture()
        field = (v - c) * 0.012
        np.testing.assert_allclose(tether(v, field, u, d, c, r), field, atol=1.0e-12)


def projection(values):
    w = pack(values)
    response = np.array([[8.0, -2.8, 0.08], [0.0, 0.31, -2.5]])
    return np.tile((w @ response.T)[:, None, :], (1, 13, 1))


class Fit(unittest.TestCase):
    def test_occluded_is_not_a_height_measurement(self):
        mask = np.zeros((80, 170), bool)
        mask[35:45, 23:101] = True
        columns = central(mask)
        mask[:, columns[1]] = False
        v = curve(mask, columns, 0.1)
        self.assertTrue(np.isnan(v[1]).all())
        np.testing.assert_allclose(v[0], [-0.45, 0.45])
        with self.assertRaises(ValueError):
            central(mask * 0)

    def test_unlocks_missing_control(self):
        goal = projection({"eyeWideLeft": 0.72, "eyeWideRight": 0.68})
        base = {"jawOpen": 0.3}
        updated, rec = fit(base, goal, goal, projection)
        self.assertEqual(rec["status"], "updated")
        self.assertAlmostEqual(updated["eyeWideLeft"], 0.72, delta=0.035)
        self.assertNotIn("eyeBlinkRight", updated)
        self.assertEqual(updated["jawOpen"], 0.3)
        self.assertEqual(base, {"jawOpen": 0.3})

    def test_resolves_upper_and_lower(self):
        goal = projection(
            {
                "eyeBlinkLeft": 0.22,
                "eyeBlinkRight": 0.2,
                "eyeSquintLeft": 0.6,
                "eyeSquintRight": 0.6,
            }
        )
        updated, rec = fit({}, goal, goal, projection)
        self.assertEqual(rec["status"], "updated")
        self.assertAlmostEqual(updated["eyeBlinkRight"], 0.2, delta=0.03)
        self.assertAlmostEqual(updated["eyeSquintLeft"], 0.6, delta=0.04)
        self.assertNotIn("eyeWideLeft", updated)
        self.assertEqual(rec["samples"], [26, 26])

    def test_refuses_missing_or_conflicting_reading(self):
        goal = projection({"eyeWideLeft": 0.7})
        for altered in [goal * float("nan"), goal + 2.7]:
            updated, rec = fit({}, goal, altered, projection)
            self.assertEqual(rec["status"], "insufficient")
            self.assertFalse(updated)
        with self.assertRaises(ValueError):
            changed({}, np.zeros((2, 2)))

    def test_requires_an_observed_improvement(self):
        goal = projection({})
        updated, rec = fit({}, goal, goal, projection)
        self.assertEqual(rec["status"], "kept")
        self.assertFalse(updated)
