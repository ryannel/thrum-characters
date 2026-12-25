"""Cross-sections used in interaction and motion evidence."""

import unittest
from pathlib import Path
import sys
import numpy as np
from itertools import product
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.mesh_cut import section, interior


class SectionTest(unittest.TestCase):
    def setUp(self):
        self.v = np.array(list(product([-1.0, 1.0], repeat=3)))
        self.t = ConvexHull(self.v).simplices

    def test_turned_barycentric_cut(self):
        B = Rotation.from_rotvec([0.35, -0.65, 0.91]).as_matrix()
        h = np.array([7.0, 1600.0, -13.0])
        v = self.v @ B + h
        origin = h + 0.27 * B[2]
        ix, r, w = section(v, self.t, origin, B)
        self.assertEqual(len(ix), 8)
        xyz = (w @ v[self.t[ix]] - origin) @ B.T
        np.testing.assert_allclose(xyz[:, :, 2], 0.0, atol=1.0e-10)
        np.testing.assert_allclose(xyz[:, :, :2], r, atol=1.0e-10)
        np.testing.assert_allclose(np.max(abs(r), axis=2), 1.0, atol=1.0e-10)
        np.testing.assert_allclose(w.sum(2), 1.0, atol=1.0e-10)
        self.assertFalse((w < 0).any())

    def test_fill_reversed_and_clipped(self):
        _, r, _ = section(self.v, self.t, np.zeros(3), np.eye(3))
        mask = interior(r * 3.1 + 4.0, 9, 9)
        self.assertEqual(int(mask.sum()), 49)
        np.testing.assert_array_equal(mask, interior(r[:, ::-1] * 3.1 + 4.0, 9, 9))
        self.assertEqual(int(interior(r * 3.1, 8, 8).sum()), 16)
        np.testing.assert_array_equal(interior(r * 10.0 + 2.0, 4, 4), True)

    def test_void_and_inner_loop(self):
        _, r, _ = section(self.v, self.t, [0.0, 0.0, 3.0], np.eye(3))
        self.assertEqual(r.shape, (0, 2, 2))
        self.assertFalse(interior(r, 11, 11).any())
        _, r, _ = section(self.v, self.t, np.zeros(3), np.eye(3))
        mask = interior(np.concatenate((r * 4.2, r * 1.1)) + 5.0, 11, 11)
        self.assertEqual(int(mask.sum()), 81 - 9)
        self.assertFalse(mask[5, 5])

    def test_vertex_in_plane(self):
        v = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, 1.0], [-1.0, 0.0, -1.0]]
        )
        t = np.array([[0, 1, 2], [0, 1, 3]])
        idx, lines, w = section(v, t, np.zeros(3), np.eye(3))
        np.testing.assert_array_equal(idx, [0])
        self.assertGreater(np.linalg.norm(lines[0, 0] - lines[0, 1]), 0.5)
        with self.assertRaises(ValueError):
            section(v, t, np.zeros(3), np.eye(3) * 2)
        with self.assertRaises(ValueError):
            section(v, t + 1, np.zeros(3), np.eye(3))
        with self.assertRaises(ValueError):
            interior(lines * float("nan"), 10, 12)


if __name__ == "__main__":
    unittest.main()
