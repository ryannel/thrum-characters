"""An expression while the body moves needs a known coordinate system."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.coupling import local, Interaction


class MotionSeparation(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]) + [
            14.0,
            15.0,
            1500.0,
        ]
        self.c = Interaction(
            self.rest, np.array([[0, 1, 2], [0, 2, 3]]), ["rim", "rim", "chin", "chin"]
        )
        self.a = self.rest + np.array([[0, 0, 0], [0, 0, 0], [0, 1, 3], [0, 1, 3]])
        self.b = self.rest + np.array(
            [[0.2, 0, 0], [0, 0.12, 0], [0, 0.13, 0.2], [0, 0, 0.1]]
        )

    def test_exact_parent_motion_with_independent_secondary(self):
        R = Rotation.from_rotvec([0.42, -0.22, 0.91]).as_matrix()
        h = np.array([0.0, 15.0, 1490.0])
        j = np.array([31.0, 44.0, 1100.0])

        def recover(points):
            return local((points - h) @ R.T + j, h, j, R)

        r, d = self.c.measure(
            self.a, recover(self.b), recover(self.a + self.b - self.rest)
        )
        np.testing.assert_allclose(d, 0.0, atol=1.0e-10)
        self.assertAlmostEqual(r["chin"]["gain"], 1.0)
        self.assertAlmostEqual(r["chin"]["cosine"], 1.0)
        self.assertGreater(r["chin"]["secondary"], 0.1)
        self.assertIsNone(r["rim"]["gain"])

    def test_freeze_and_reversal(self):
        r, d = self.c.measure(self.a, self.b, self.b)
        self.assertEqual(r["chin"]["gain"], 0.0)
        self.assertIsNone(r["chin"]["cosine"])
        self.assertAlmostEqual(r["chin"]["rms"], np.sqrt(10.0))
        c = self.b - (self.a - self.rest)
        r, _ = self.c.measure(self.a, self.b, c)
        self.assertAlmostEqual(r["chin"]["gain"], -1.0)
        self.assertAlmostEqual(r["chin"]["cosine"], -1.0)

    def test_quiet_point_starts_moving(self):
        p = self.b + self.a - self.rest
        p[1, 2] += 0.43
        r, _ = self.c.measure(self.a, self.b, p)
        self.assertEqual(r["rim"]["node"], 1)
        self.assertAlmostEqual(r["rim"]["peak"], 0.43)
        self.assertAlmostEqual(r["rim"]["affected"], 1.0 / 3.0)
        self.assertAlmostEqual(r["chin"]["peak"], 0.0)

    def test_reflection_and_shape_change(self):
        with self.assertRaises(ValueError):
            local(self.a, self.b[0], self.a[0], np.diag([-1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            self.c.measure(self.a, self.b, self.a[:-1])
        with self.assertRaises(ValueError):
            self.c.measure(self.a, self.b, self.a * np.nan)
