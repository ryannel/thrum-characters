"""Analytic, public tests without portraits, Blender, grooms or a network."""

import unittest
import numpy as np
from scipy import sparse
from fields import subdivision
from constraint import gradients, constrained
from solve import equations, project
from base import triangles, unit


class GradientProjection(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0, 0, 0], [3, 0, 0], [3, 2, 0], [0, 2, 0]], float)
        self.q = np.array([[0, 1, 2, 3]])
        self.g = gradients(self.v, self.q, sparse.eye(4, format="csr"))

    def test_derivative_norm(self):
        # The gradient magnitude must be independent of triangle frame.
        z = self.v @ np.array([3, 4, 0])
        x, y = self.g
        np.testing.assert_allclose(np.hypot(x @ z, y @ z), 5, atol=1e-10)
        value, notes = constrained(z, [self.g], radius=0.36)
        self.assertLessEqual(notes["maxGradient"], 0.360001)
        self.assertGreater(notes["maxGradient"], 0.35)
        self.assertAlmostEqual(value[0] + value[2], value[1] + value[3], delta=1e-8)
        self.assertEqual(project(self.v, triangles(self.q), value)["inversions"], 0)

    def test_known_solution(self):
        offsets = self.v @ np.array([0.15, -0.13, 0])
        x, y = self.g
        projected, _ = constrained(offsets, [self.g])
        np.testing.assert_array_equal(projected, offsets)
        edges = (
            np.array([0, 1, 2, 3]),
            np.array([1, 2, 3, 0]),
            np.tile(unit(np.array([[-0.15, 0.13, 1.0]])), (4, 1)),
            np.ones(4),
        )
        a, b, _ = equations(self.v, sparse.eye(4, format="csr"), edges)
        np.testing.assert_allclose(a @ offsets, b, atol=1e-11)

    def test_exact_stencil_lock(self):
        cube = np.array(
            [
                [0, 3, 2, 1],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ]
        )
        op, _ = subdivision(cube, 8)
        np.testing.assert_allclose(op @ np.ones(8), 1)
        z = np.arange(8, dtype=float)
        z[op[0].indices] = 0
        self.assertEqual((op @ z)[0], 0)
        self.assertGreater((op @ z).max(), 0)

    def test_degenerate_rejected(self):
        v = self.v.copy()
        v[1] = v[0]
        with self.assertRaises(ValueError):
            gradients(v, self.q, sparse.eye(4, format="csr"))


if __name__ == "__main__":
    unittest.main()
