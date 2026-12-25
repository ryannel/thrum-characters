"""Checks on independently executable linear contact examples."""

import unittest
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.articulated_contact import (
    Cuts,
    witnesses,
    material_kernel,
    restrict,
    separation,
)
from harness.separation import axes


class ArticulatedContact(unittest.TestCase):
    def test_exact_projection(self):
        # A non-axis-aligned cut at a mixture of two expression poses.
        V = np.array([[0.6, 0.8, 0.0]])
        P = np.array([[0.35, 0.65]])
        A = np.array([[0.25, 0.75, -1.0, 0.0]])
        q = Cuts(sparse.csr_matrix(A), V, P, np.array([1.5]))
        w = np.array([[3.0, -0.55], [-0.55, 1.0]])
        g = np.array(
            [
                [1.0, 0.1, 0.2, 0],
                [0.1, 1.0, 0.1, 0.2],
                [0.2, 0.1, 1.0, 0.1],
                [0.0, 0.2, 0.1, 1.0],
            ]
        )
        d, stat = restrict(q, w, g, slack=1.0e-9)
        u = np.einsum("i,j,k->ijk", np.linalg.solve(w, P[0]), g @ A[0], V[0])
        u *= 1.5 / q.evaluate(u)[0]
        np.testing.assert_allclose(d, u, atol=1.0e-7)
        self.assertAlmostEqual(q.evaluate(d)[0], 1.5, places=6)

    def test_paired_poses_and_fixed_vertices(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        K = material_kernel(p, tri, np.array([1.0, 1.0, 1.0, 0.0]))
        cuts = Cuts(
            sparse.csr_matrix([[1.0, 0.0, 0.0, -1.0]] * 2),
            np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]),
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([0.5, 0.9]),
        )
        x, log = restrict(cuts, np.eye(2), K, slack=1.0e-8)
        np.testing.assert_allclose(x[:, 0, 1], [0.5, -0.9], atol=1.0e-6)
        np.testing.assert_array_equal(x[:, 3], 0.0)
        self.assertGreater(x[0, 2, 1], 0.1)
        self.assertLess(x[1, 2, 1], -0.1)
        self.assertLess(log["shortfall"][-1], 1.0e-6)

    def test_inactive_and_conflicting(self):
        def bound(z, b):
            return Cuts(
                sparse.eye(1, format="csr"),
                np.array([[0.0, 0.0, z]]),
                np.ones((1, 1)),
                np.array([b]),
            )

        a = bound(1.0, -0.1)
        d, _ = restrict(a, np.eye(1), np.eye(1))
        np.testing.assert_array_equal(d, 0.0)
        q = Cuts.stack([bound(1.0, 1.0), bound(-1.0, 1.0)])
        d, r = restrict(q, np.eye(1), np.eye(1))
        self.assertGreaterEqual(r["shortfall"][-1], 0.99)
        self.assertLess(np.max(abs(d)), 1.0e-5)
        with self.assertRaises(ValueError):
            restrict(q, np.eye(1), np.zeros((1, 1)))

    def test_separating_an_intersection(self):
        tri = np.arange(6).reshape(2, 3)
        p = np.array(
            [[0, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 1, 0]], float
        )
        current = p.copy()
        current[2, 2] = -1.0
        op = sparse.eye(6, format="csr")[:, :3]
        q = witnesses(
            p, current, np.ones(1), tri, np.array([[0, 1]]), op, all_pairs=True
        )
        self.assertEqual(len(q.floor), 9)
        d, _ = restrict(q, np.eye(1), np.eye(3))
        x = current + op @ d[0]
        self.assertGreater(axes(x[tri[:1]], x[tri[1:]])[1][0], 0.04)
        with self.assertRaises(ValueError):
            witnesses(
                p,
                current,
                np.ones(1),
                tri,
                np.array([[0, 1]]),
                sparse.csr_matrix((6, 3)),
            )
        with self.assertRaises(ValueError):
            separation(current, current, tri[:1], tri[1:])

    def test_incomplete_measurement(self):
        with self.assertRaises(ValueError):
            Cuts.stack([])
        with self.assertRaises(ValueError):
            Cuts(sparse.eye(1), np.zeros((1, 3)), np.ones((1, 1)), np.zeros(1))
