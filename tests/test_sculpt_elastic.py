"""Stretch constraints on synthetic quads, independent of private body geometry."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import catmull
from harness.elastic import (
    all_halves,
    jacobian,
    limit_operator,
    penalty,
    stabilize,
    stretches,
)
from harness.jointfit import slide


def cube():
    v = np.array(
        [
            [-1, -1, 0],
            [1, -1, 0],
            [1, 1, 0],
            [-1, 1, 0],
            [-1, -1, 2],
            [1, -1, 2],
            [1, 1, 2],
            [-1, 1, 2],
        ],
        float,
    )
    q = np.array(
        [
            [3, 2, 1, 0],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ]
    )
    return v, q


class Elastic(unittest.TestCase):
    def test_isometry(self):
        v, q = cube()
        J, area = jacobian(v, all_halves(q))
        self.assertEqual(len(area), 24)
        np.testing.assert_allclose(area, 2.0)
        p = Rotation.from_rotvec([0.2, 0.9, -1.2]).apply(v) + [5, 3, -4]
        lo, hi, *_ = stretches(J @ p)
        np.testing.assert_allclose(lo, 1.0)
        np.testing.assert_allclose(hi, 1.0)
        lo, hi, *_ = stretches(J @ (3.0 * p))
        np.testing.assert_allclose(hi, 3.0)
        with self.assertRaises(ValueError):
            jacobian(np.zeros_like(v), all_halves(q))

    def test_limit_is_invariant(self):
        v, q = cube()
        expected = limit_operator(q, len(v)) @ v
        S, q1 = catmull(len(v), q)
        actual = limit_operator(q1, S.shape[0]) @ S @ v
        np.testing.assert_allclose(actual[: len(v)], expected, atol=1.0e-12)
        np.testing.assert_allclose(limit_operator(q, len(v)) @ np.ones(len(v)), 1.0)

    def test_analytic_gradient(self):
        # Compression, extension and the oriented barrier in a single batch.
        z = np.array(
            [
                [0.23, 0.04, 0.05],
                [0, 1.3, -0.08],
                [1.77, 0.6, 0],
                [0.1, 1.0, 0.04],
                [0.7, 0, 0],
                [0, -0.24, 0.1],
            ],
            float,
        )
        w = np.array([0.4, 0.22, 1.1])
        n = np.tile([0.0, 0.0, 1.0], (3, 1))

        def evaluate(x):
            return penalty(x, w, n, 0.59, 1.42)

        loss, g = evaluate(z)
        self.assertGreater(loss, 0)
        for k in range(z.size):
            change = np.zeros_like(z)
            change.flat[k] = 1.0e-6
            expect = (evaluate(z + change)[0] - evaluate(z - change)[0]) / 2.0e-6
            self.assertAlmostEqual(g.flat[k], expect, places=7)

    def test_free_only(self):
        rest, q = cube()
        p = rest.copy()
        p[7] = 0.94 * p[6] + 0.06 * p[7]
        free = np.zeros(len(p))
        out, _ = stabilize(p, rest, q, free)
        np.testing.assert_array_equal(out, p)
        free[7] = 1.0
        out, info = stabilize(p, rest, q, free, floor=0.65, levels=1)
        np.testing.assert_array_equal(out[:7], p[:7])
        self.assertEqual(info["changed"], 1)
        J, _ = jacobian(rest, all_halves(q))
        self.assertGreater(
            stretches(J @ out)[0].min(), stretches(J @ p)[0].min() + 0.15
        )

    def test_clear_surface_remains_fixed(self):
        v, q = cube()
        for free in [np.ones(len(v)), np.full(len(v), 0.02)]:
            p, info = stabilize(v, v, q, free, floor=0.55)
            self.assertEqual(info["changed"], 0)
            np.testing.assert_array_equal(p, v)

    def test_corrective_then_skin(self):
        v, _ = cube()
        vec = np.array([0.1, -0.34, 0.4])
        pivot = np.array([0.2, 0.1, 0.3])
        w = np.linspace(0.0, 1.0, len(v))
        delta = 0.03 * v
        p, S = slide(v, delta, w, pivot, vec)
        a = v + delta
        b = Rotation.from_rotvec(vec).apply(a - pivot) + pivot
        np.testing.assert_allclose(p, a + w[:, None] * (b - a), atol=1.0e-12)
        y, _ = slide(v, np.zeros_like(delta), w, pivot, vec)
        np.testing.assert_allclose(
            p - y, np.einsum("nij,nj->ni", S, delta), atol=1.0e-12
        )
