"""Exercise portable skin reduction without a private capture or existing clip."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.reduction import (
    hierarchy,
    skin,
    reduced,
    inverse_error,
    sparse_top,
    reduce_batch,
)


class SkinReduction(unittest.TestCase):
    def test_descendants(self):
        M = hierarchy([-1, 0, 1, 1, 3])
        np.testing.assert_array_equal(M[1], [0.0, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_array_equal(M[3], [0.0, 0.0, 0.0, 1.0, 1.0])
        for bad in ([1, 0], [-1, 2], [-2, 0]):
            with self.assertRaises(ValueError):
                hierarchy(bad)

    def test_rotating_lever_instead_of_average(self):
        # The second point is three times as far from the hinge. After
        # subdivision the output point must inherit 3/4 of its rotation.
        v = np.array([[0.025, 0.0, 0.0], [0.075, 0.0, 0.0]])
        op = sparse.csr_matrix([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
        cage = np.eye(2)
        x = op @ v
        w = reduced(op, v, cage, x, np.zeros((2, 3)), [-1, 0], budget=2, radius=1.0e-6)
        np.testing.assert_allclose(w[0], [0.25, 0.75], atol=1.0e-7)
        np.testing.assert_allclose(w[1:], cage)
        for degrees in (-132.0, -14.0, 36.0, 88.0):
            A = np.tile(np.eye(3, 4), (2, 1, 1))
            A[1, :, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
            A[:, :, 3] = [0.047, -0.005, 0.104]
            target = op @ skin(v, cage, A)
            np.testing.assert_allclose(skin(x, w, A), target, atol=1.0e-8)
            self.assertGreater(np.linalg.norm(skin(x, op @ cage, A) - target), 0.0025)

    def test_all_rigid_exact_and_empty(self):
        rng = np.random.default_rng(108)
        v = rng.normal(size=(11, 3))
        parent = [-1, 0, 1, 1, 2, 2]
        piv = rng.normal(size=(6, 3))
        cage = np.eye(6)[rng.integers(6, size=11)]
        op = sparse.eye(11, format="csr")
        w = reduced(op, v, cage, v + 0.005, piv, parent)
        np.testing.assert_allclose(w, cage)
        with self.assertRaises(ValueError):
            reduced(op, v, cage * 0.5, v, piv, parent)

    def test_nonnegative_and_budgeted(self):
        Q = np.tile(np.eye(5), (4, 1, 1))
        choices = np.tile(np.arange(5), (4, 1))
        B = np.array(
            [
                [0.3, 0.28, 0.2, 0.08, 0.14],
                [0.05, -0.2, 1.15, 0.0, 0.0],
                [0.2, 0.2, 0.2, 0.2, 0.2],
                [0.0, 0.0, 1.0, 0.0, 0.0],
            ]
        )
        ids, w = reduce_batch(Q, B, choices, 3)
        skin = np.zeros_like(w)
        i, j = np.where(w > 0.0)
        skin[i, ids[i, j]] = w[i, j]
        self.assertTrue(((skin > 0).sum(1) <= 3).all())
        np.testing.assert_allclose(w.sum(1), 1)
        np.testing.assert_allclose(skin[1], [0.0, 0.0, 1.0, 0.0, 0.0])
        np.testing.assert_allclose(skin[0, :3], B[0, :3] + 0.22 / 3.0)
        rigid = sparse_top(skin, 1)
        np.testing.assert_array_equal((rigid > 0).sum(1), 1)

    def test_large_batch_and_permutation(self):
        rng = np.random.default_rng(18)
        v = rng.normal(size=(12, 3))
        cage = rng.dirichlet(np.ones(6), len(v))
        op = sparse.csr_matrix(rng.dirichlet(np.ones(len(v)), 8240))
        out = op @ v
        parents = np.array([-1, 0, 0, 1, 1, 4])
        p = rng.normal(size=(6, 3))
        a = reduced(op, v, cage, out, p, parents)
        self.assertTrue(((a > 0).sum(1) <= 4).all())
        np.testing.assert_allclose(a.sum(1), 1.0)
        self.assertGreaterEqual(a.min(), 0.0)
        pos = np.array([0, 5, 4, 2, 1, 3])
        permute = np.where(parents[pos] == -1, -1, np.argsort(pos)[parents[pos]])
        b = reduced(op, v, cage[:, pos], out, p[pos], permute)
        np.testing.assert_allclose(b, a[:, pos], atol=1.0e-7)

    def test_local_residual_is_a_direction(self):
        R = Rotation.from_euler("y", 29, degrees=True).as_matrix()
        A = np.tile(np.eye(3, 4), (2, 1, 1))
        A[1, :, :3] = R
        A[:, :, 3] = [[14, 5, 6], [1, 8, 7]]
        w = np.array([[0.5, 0.5], [0.25, 0.75], [0.96, 0.04]])
        d = np.eye(3)
        x = inverse_error(d, w, A, damping=1.0e-9)
        np.testing.assert_allclose(skin(x, w, A) - skin(d * 0, w, A), d, atol=1.0e-8)
        A[1, :, :3] = np.diag([-1, -1, 1])
        np.testing.assert_allclose(inverse_error(d, w, A)[0], 0)


if __name__ == "__main__":
    unittest.main()
