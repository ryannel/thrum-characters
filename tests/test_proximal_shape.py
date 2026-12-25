"""Bounds for the two-sided local shaping basis."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.proximal import Facing
from harness.proximal_shape import qualities, safe, facing_strip


class StripTest(unittest.TestCase):
    def setUp(self):
        a = np.array(
            [
                [x, y, z]
                for x in [-5.0, -1.0, -0.3]
                for y in [0.0, 3.0, 5.0, 10.0]
                for z in [-2.0, 0.0, 1.5, 2.0]
            ]
        )
        self.p = np.vstack([a, a * [-1, 1, 1]])
        self.a, self.b = np.split(np.arange(len(self.p)), 2)
        self.frame = Facing.locate(a, self.p[self.b], [1, 0, 0])
        self.strip = facing_strip(self.frame, self.p, self.a, self.b)

    def test_partition_and_floor(self):
        u = self.strip
        self.assertGreater(len(u.vertices), 2)
        np.testing.assert_allclose(u.basis.sum(1), 1.0)
        np.testing.assert_array_equal(u.apply(np.zeros(12)), 0.0)
        q = self.p.copy()
        q[u.vertices] += u.apply(np.ones(12))
        gap = q[self.b, 0].min() - q[self.a, 0].max()
        self.assertGreaterEqual(gap, 0.035 - 1.0e-9)
        self.assertLess(gap, 0.6)
        np.testing.assert_array_equal(q[:, 1:], self.p[:, 1:])

    def test_actions_follow_rotated_frame(self):
        R = Rotation.from_rotvec([0.31, 0.53, -0.42]).as_matrix()
        p = self.p @ R + [2.0, 1520.0, -42.0]
        f = Facing.locate(p[self.a], p[self.b], R[0], R[1])
        new = facing_strip(f, p, self.a, self.b)
        w = np.arange(12) / 12.0
        np.testing.assert_array_equal(self.strip.vertices, new.vertices)
        np.testing.assert_allclose(self.strip.apply(w) @ R, new.apply(w), atol=1.0e-10)

    def test_bad_geometry_and_weights(self):
        with self.assertRaises(ValueError):
            facing_strip(self.frame, self.p, self.a, self.a)
        for w in (np.ones(6), np.full(12, np.nan), np.full(12, 1.1)):
            with self.assertRaises(ValueError):
                self.strip.apply(w)
        tri = np.array([[0, 1, 4]])
        self.assertTrue(safe(qualities(self.p, self.p, tri)))
        q = self.p.copy()
        q[[0, 1]] = q[[1, 0]]
        self.assertFalse(safe(qualities(self.p, q, tri)))
