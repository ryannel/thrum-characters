import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.plane import Plane
from inspection.ocular import contour, analyze, RINGS


def eye(aperture=9.0, lift=0.0, dx=0.0, side=1):
    plane = Plane(np.array([0.0, 0.0]), 0.1, (344, 206), 0.1)
    marks = np.zeros((478, 2))
    t = np.linspace(0.0, 1.0, 9)
    for k, i in zip(RINGS[side][:2], [-1.0, 1.0]):
        marks[k] = np.stack(
            [
                (t - 0.5) * 245.0 * (1.0 if side else -1.0) + 10.0 * dx,
                np.sin(t * np.pi) * (i * 5.0 * aperture - 10.0 * lift),
            ],
            1,
        )
    return contour(plane, marks, side)


def model(e):
    return e.raw, np.zeros_like(e.raw), e.pupil


def get(a, b, p, q, other=None):
    rows, summary = analyze(
        [(a, a), (b, other if other is not None else b)], [p, q], 0.1, 0.2
    )
    return {r["channel"]: r for r in rows}, summary


class EyeTests(unittest.TestCase):
    def test_change_separated_from_bias(self):
        a, b = eye(), eye(6.0, 0.6)
        c, d = eye(dx=1.0), eye(6.0, 0.6, 1.0)
        tr, _ = get(a, b, model(c), model(d))
        self.assertAlmostEqual(tr["closure"]["error"], 0.0)
        self.assertGreater(tr["neutral_overlap"]["error"], 0.04)
        self.assertLess(tr["lower_lift"]["error"], 0.25)
        frozen, _ = get(a, b, model(a), model(a))
        self.assertEqual(frozen["closure"]["status"], "failed")
        self.assertEqual(frozen["lower_lift"]["status"], "failed")

    def test_closed_lid_leak_cannot_hide_behind_mark_separation(self):
        for side in [0, 1]:
            a = eye(side=side)
            b = eye(0.9, side=side)
            self.assertTrue(b.closed)
            q, _ = get(a, b, model(a), model(b))
            self.assertEqual(q["posed_opening"]["status"], "failed")
            self.assertNotIn("posed_pupil", q)
            q, _ = get(a, b, model(a), (np.zeros_like(a.raw), b.raw, b.pupil))
            self.assertEqual(q["posed_opening"]["status"], "close")
            self.assertAlmostEqual(q["closure"]["error"], 0.0)

    def test_disagreeing_mirror_or_empty_overlap(self):
        a, b = eye(), eye(4.0)
        q, s = get(a, b, model(a), model(b), eye(0.4))
        self.assertEqual(s["coverage"], 0.0)
        self.assertTrue(
            all(v["status"] == "weak" and v["error"] is None for v in q.values())
        )
        q, _ = get(a, b, model(a), (np.zeros_like(a.raw), b.raw, b.pupil))
        self.assertEqual(q["lower_lift"]["status"], "weak")
        self.assertEqual(q["posed_overlap"]["status"], "failed")

    def test_looking_in_wrong_direction(self):
        a, b = eye(), eye(5.0)
        q, _ = get(
            a, b, model(a), (b.raw, np.zeros_like(b.raw), b.pupil + [26.0, -3.0])
        )
        self.assertEqual(q["posed_pupil"]["status"], "failed")
        self.assertEqual(q["pupil_shift"]["status"], "failed")
        self.assertEqual(q["closure"]["status"], "close")

    def test_wrong_camera_and_invalid_shapes(self):
        with self.assertRaises(ValueError):
            eye(dx=14.0)
        a = eye()
        with self.assertRaises(ValueError):
            get(a, a, model(a), (a.raw[4:], a.raw[4:], a.pupil))
        with self.assertRaises(ValueError):
            analyze([(a, a), (a, a)], [model(a)] * 2, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
