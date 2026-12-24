"""Known profile motion in a fixed frame. No camera-specific corrections."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection import outline_motion as om


class OutlineMotion(unittest.TestCase):
    def setUp(self):
        self.pitch = 0.16
        self.seed = 158.0
        self.y = (np.arange(810) - self.seed) * self.pitch

    def outline(self, dx=0.0, dy=0.0, nose=0.0):
        def bump(where, width, height):
            return height * np.exp(-0.5 * ((self.y - where) / width) ** 2)

        return (
            45
            + bump(0, 3.8, 29 + nose)
            + bump(27 + dy, 2.7, 16 + dx)
            + bump(43, 2.7, 15)
            + bump(65, 7, 10)
            - np.maximum(0.0, self.y - 70.0)
        ) / self.pitch

    def read(self, s, t):
        return om.measure(s, t, self.pitch, self.seed)

    def test_motion_not_hidden_by_nose(self):
        a, b = self.outline(), self.outline(dx=-2.0, dy=-6.0, nose=-2.0)
        m = self.read(a, b)
        self.assertTrue(m["complete"])
        q = m["main"]
        self.assertAlmostEqual(q["back"], 2.0, delta=0.1)
        self.assertAlmostEqual(q["rise"], 6.0, delta=0.14)
        self.assertAlmostEqual(q["nose_dx"], -2.0, delta=0.1)
        self.assertAlmostEqual(q["neutral_span"], q["active_span"], delta=0.13)
        self.assertAlmostEqual(q["to_chord"], q["neutral"] - q["active"], places=8)
        move = self.read(a, self.outline(dx=-2.0, dy=-6.0))
        self.assertAlmostEqual(move["main"]["to_chord"], q["to_chord"], delta=0.03)
        self.assertLess(om.contrast(move, m)["nose_dx"]["high"], -1.8)

    def test_same_camera_frame(self):
        a, b = self.outline(), self.outline(dx=1.4, dy=-3.0)
        m = self.read(a, b)
        z = self.read(np.roll(a - 53.0, 9), np.roll(b - 53.0, 9))
        for k, r in m["main"].items():
            self.assertAlmostEqual(z["main"][k], r, places=7)
        self.assertLess(m["main"]["back"], -1.0)
        self.assertTrue(
            all(abs(v["error"]) < 1.0e-7 for v in om.contrast(z, m).values())
        )

    def test_chord_rotation(self):
        a = dict(
            nose=np.array([34.0, 11.0]),
            upper=np.array([25.0, 32.0]),
            lower=np.array([23.0, 53.0]),
            chin=np.array([15.0, 71.0]),
            span=9.0,
        )
        b = dict(nose=np.array([32.0, 13.0]), upper=np.array([20.0, 27.0]), span=12.0)
        r = om.relative(a, b)
        rot = np.array([[0.6, -0.8], [0.8, 0.6]])

        def transform(s):
            return {
                k: x @ rot + [8.0, -3.0] if k != "span" else x for k, x in s.items()
            }

        y = om.relative(transform(a), transform(b))
        for k in ("neutral", "lower", "active", "to_chord", "along_chord"):
            self.assertAlmostEqual(r[k], y[k])
        self.assertNotAlmostEqual(r["rise"], y["rise"])

    def test_missing_and_ambiguous(self):
        v = self.outline()
        g = v.copy()
        g[(self.y > 19) & (self.y < 24)] = np.nan
        r = self.read(v, g)
        self.assertFalse(r["complete"])
        self.assertIsNone(om.contrast(self.read(v, v), r))
        self.assertIsNone(self.read(v, np.full_like(g, np.nan))["main"])
        double = v + 45 * np.exp(-0.5 * ((self.y - 17) / 1.2) ** 2)
        self.assertIsNone(self.read(v, double)["main"])
        self.assertIsNone(self.read(v[:440], v[:440])["main"])
        with self.assertRaises(ValueError):
            self.read(v, v[:-1])
        with self.assertRaises(ValueError):
            om.points(v, 0.0001, self.seed)
