"""Synthetic tests for the surface reconstruction and exact Multires correspondence."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "proof/98-sculpt")]
from base import unit, triangles, catmull
from harness.surface import adjacency, ratio, damp_foldovers, Integrator, depth_gauge
from harness.contact import smooth_skin
from harness.correctives import basis
from multires import corners, lookup, limit
from scipy.spatial.transform import Rotation


def plane(n):
    v = np.indices((n, n)).reshape(2, -1).T
    p = np.column_stack(
        (
            (v[:, 1] - (n - 1) / 2) * 0.01,
            (v[:, 0] - (n - 1) / 2) * 0.01,
            np.zeros(len(v)),
        )
    )
    ids = np.arange(len(v)).reshape(n, n)[:-1, :-1].ravel()
    return p, ids[:, None] + np.array([0, 1, n + 1, n])


class Differential(unittest.TestCase):
    def test_slope_and_missing_region(self):
        v, q = plane(22)
        p = Integrator(v, q, scale=0.003)
        n = unit(np.array([-0.12, 0.04, 1.0]))
        signals = [
            (
                np.tile(n, (len(v), 1)),
                np.ones(len(v)),
                np.zeros(len(v)),
                np.zeros(len(v)),
                None,
            )
        ]
        for _ in range(5):
            p.step(signals, [], radius=0.9, stiff=0.1, retention=0.02, limit=0.04)
        w = p.geometry()
        self.assertLess(float(np.std(w @ n)), 0.001)
        self.assertGreater(float(np.ptp(w[:, 2])), 0.02)
        p = Integrator(v, q)
        empty = [
            (
                np.zeros_like(v),
                np.zeros(len(v)),
                np.zeros(len(v)),
                np.zeros(len(v)),
                None,
            )
        ]
        p.step(empty, [])
        np.testing.assert_array_equal(p.geometry(), v)

    def test_crossed_edge_backtracks(self):
        v, q = plane(18)
        t = triangles(q)
        p = v.copy()
        p[104, 0] += 0.032
        self.assertLess(ratio(v, p, t).min(), 0.0)
        damped, alpha = damp_foldovers(v, p, t, adjacency(q, len(v))[-1])
        self.assertGreaterEqual(ratio(v, damped, t).min(), 0.28)
        self.assertEqual(alpha[-1], 1.0)

    def test_relative_depth_robust_to_outliers(self):
        rng = np.random.default_rng(99)
        xy = rng.normal(size=(5000, 2)) * 0.27
        z = rng.uniform(-0.2, 0.2, len(xy))
        observed = 0.94 * z + 0.032 + xy @ [0.02, -0.06]
        observed[::7] += 0.39
        gap, confidence, _ = depth_gauge(observed, z, xy, np.ones(len(xy)))
        self.assertLess(np.median(abs(gap)), 0.002)
        self.assertGreater(confidence, 0.95)

    def test_heat_preserves_simplex(self):
        v, q = plane(16)
        skin = np.eye(5)[np.arange(len(v)) % 5]
        smooth = smooth_skin(v, q, skin, list("abcde"))
        self.assertGreaterEqual(np.min(smooth), 0.0)
        np.testing.assert_allclose(smooth.sum(1), 1.0)
        self.assertLessEqual(np.max((smooth > 0).sum(1)), 4)

    def test_corrective_targets_independent(self):
        for joint, targets in basis():
            q = Rotation.from_rotvec(np.deg2rad([v for _, v in targets])).as_quat()[
                :, :3
            ]
            np.testing.assert_allclose(
                q @ np.linalg.pinv(q), np.eye(len(q)), atol=1.0e-10
            )


class Correspondence(unittest.TestCase):
    def test_permutation_and_weld_checks(self):
        v, q0 = plane(3)
        q = q0
        for level in range(1, 4):
            op, q = catmull(len(v), q)
            v = op @ v
            order = np.random.default_rng(7).permutation(len(v))
            loops = order[q].ravel()
            uv = corners(len(q0), level).reshape(-1, 2) / (2**level)
            ans = lookup(q0, q, level, loops, uv, len(v))
            np.testing.assert_array_equal(ans[order], np.arange(len(v)))
            loops[0] = loops[1]
            with self.assertRaises(ValueError):
                lookup(q0, q, level, loops, uv, len(v))

    def test_limit_at_original_vertices(self):
        from harness.surface import body_quads
        from harness.space import base, BODY

        q = body_quads()
        v = base()[:BODY]
        op, sub = catmull(len(v), q)
        np.testing.assert_allclose(
            limit(v, q), limit(op @ v, sub)[: len(v)], atol=1.0e-9
        )
