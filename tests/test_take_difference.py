"""One known translated rest shape, independently edited motion, and bad clocks."""

import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.take_difference import matching, difference


class TakeDifference(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(4 * 6 * 3, dtype="f").reshape(4, 6, 3)
        self.y = self.x + [2.0, 0.0, 0.0]
        self.y[2, 3] += [0.0, -3.0, 4.0]
        self.r = dict(
            names=["head"],
            fps=24,
            level=1,
            steps=4,
            frames=[
                dict(
                    action="rest" if not i else "smile",
                    controls={} if not i else {"smile": i / 3},
                    t=i / 4.0,
                    endpoint=i == 0,
                )
                for i in range(4)
            ],
        )
        self.m = dict(
            roots=np.arange(6),
            center=np.zeros(3),
            joint=np.zeros(6),
            origins=np.zeros((1, 3)),
            soft=np.ones(6),
        )

    def test_motion_removes_rest(self):
        m, s = difference(self.x, self.y, relative=True, limit=1.0, chunk=3)
        self.assertEqual(s["site"][2], 3)
        self.assertEqual(s["peak"], [0.0, 0.0, 5.0, 0.0])
        self.assertAlmostEqual(s["rms"][2], 5.0 / np.sqrt(6.0))
        self.assertEqual(m[2, 3], 200)
        self.assertEqual(np.count_nonzero(m), 1)
        n, t = difference(self.x, self.y, relative=False, limit=8.0)
        self.assertEqual(n[1, 2], 50)
        self.assertAlmostEqual(t["peak"][2], np.sqrt(29.0))

    def test_reject_registration_change(self):
        a = (self.r, self.m)
        matching(a, a)
        with self.assertRaises(ValueError):
            matching(a, (dict(self.r, steps=2), self.m))
        with self.assertRaises(ValueError):
            matching(a, (dict(self.r, frames=self.r["frames"][::-1]), self.m))
        with self.assertRaises(ValueError):
            matching(a, (self.r, dict(self.m, roots=self.m["roots"][::-1])))
        with self.assertRaises(ValueError):
            difference(self.x, self.y[1:])
        self.y[1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            difference(self.x, self.y)


if __name__ == "__main__":
    unittest.main()
