"""Known clear separations including transitions that fail only in between."""

import unittest
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.sliding_contact import (
    DrivenBounds,
    Bounds,
    Projection,
    planes,
    separate,
    lining,
)


class Slide(unittest.TestCase):
    def setUp(self):
        self.face = np.array([[0, 1, 2]])
        self.v = np.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, 1.0]])
        self.mobile = np.ones(3, bool)
        self.mass = np.ones(3)
        w = sparse.eye(3, format="csr")
        self.rule = planes(w, np.tile([0.0, 0.0, 1.0], (3, 1)), 0.25)

    def test_slide_past_fixed_quadrant(self):
        # Translation across a surface should be free. Penetration should stop.
        x = self.v[None]
        goal = np.tile([3.0, 1.0, -2.0], (1, 3, 1))
        sys = Projection(x, self.face, self.mobile, self.rule, self.mass)
        a, log = sys.solve(goal)
        np.testing.assert_allclose(a + x, x + [3.0, 1.0, -0.75], atol=2.0e-5)
        self.assertLess(log["margin_shortfall_mm"], 1.0e-6)
        self.assertEqual(len(self.rule.restrict(goal, 0.0).floor), 3)
        self.assertEqual(len(self.rule.restrict(x, 0.5).floor), 0)

    def test_intermediate_uses_both_fields(self):
        # Each endpoint has 1 mm clearance. At halfway another actor takes
        # up 0.6 mm. Let the two fields share the extra correction equally.
        p = np.stack([self.v, self.v])
        goal = np.tile([0.0, 0.0, -0.7], (2, 3, 1))
        half = Bounds(self.rule.rows, np.full(3, -0.15)).combination([0.5, 0.5])
        limits = Bounds.stack([self.rule.combination(a) for a in np.eye(2)] + [half])
        z, _ = Projection(p, self.face, self.mobile, limits, self.mass).solve(goal)
        np.testing.assert_allclose(z[:, :, 2], -0.15, atol=2.0e-5)

    def test_hard_surface_and_mobile_walls(self):
        p = np.vstack([self.v, self.v - [0.0, 0.0, 1.0]])
        t = np.vstack([self.face, self.face + 3])
        pairs = np.array([[0, 1]])
        for live in (self.mobile, np.ones(6, bool)):
            active = len(live)
            cuts = separate(p, t, pairs, live, 0.22)
            self.assertEqual(cuts.rows.shape, (9, 3 * active))
            trial = p[:active].copy()
            trial[:3, 2] = -2.0
            z, _ = Projection(
                p[None, :active], t[: active // 3], live, cuts, np.ones(active)
            ).solve(trial[None])
            q = p.copy()
            q[:active] += z[0]
            self.assertGreaterEqual(q[:3, 2].min() - q[3:, 2].max(), 0.21999)
        with self.assertRaises(ValueError):
            separate(p, t, np.array([[0, 0]]), self.mobile)

    def test_unilateral_sign_and_point_weight(self):
        p = np.vstack([self.v, self.v - [0.0, 0.0, 1.0]])
        active = self.mobile
        walls = lining(
            self.v,
            self.face,
            np.zeros(1, bool),
            active,
            [sparse.eye(3, format="csr")],
            p,
            self.face + 3,
        )
        toward = np.tile([0.0, 0.0, -1.0], 3)
        self.assertLess(np.min(walls.rows @ toward - walls.floor), -0.2)
        self.assertTrue(np.all(walls.rows @ (-toward) > 0))

    def test_disable_inactive_and_bound_extension(self):
        live = np.array([True, False, False])
        empty = Bounds(sparse.csr_matrix((0, 3)), np.empty(0))
        op = sparse.eye(3, format="csr")
        p = Projection(
            self.v[None],
            self.face,
            live,
            empty,
            self.mass,
            limit=0.14,
            extra=(op, np.array([0.0, 5.0, 0.0])),
        )
        d, log = p.solve(np.zeros((1, 3, 3)))
        np.testing.assert_array_equal(d[0, 1:], 0.0)
        self.assertLess(log["max_gradient"], 0.140001)
        self.assertGreater(d[0, 0, 1], 0.01)

    def test_reject_invalid_planes_and_starts(self):
        with self.assertRaises(ValueError):
            Bounds(self.rule.rows, np.ones(3))
        with self.assertRaises(ValueError):
            self.rule.combination([0.0, 0.0])
        sys = Projection(self.v[None], self.face, self.mobile, self.rule, self.mass)
        with self.assertRaises(ValueError):
            sys.solve(self.v[None], initial=np.zeros((1, 2, 3)))
        with self.assertRaises(ValueError):
            sys.solve(np.full((1, 3, 3), np.nan))
        with self.assertRaises(ValueError):
            Projection(
                self.v[None],
                self.face,
                self.mobile,
                self.rule,
                self.mass,
                smooth=np.inf,
            )

    def test_articulated_obstacle(self):
        # A horizontal obstacle rises 1.5 mm past the old wall. Only half
        # of the corrective is active at this evaluation point.
        p = np.vstack([self.v, self.v - [0.0, 0.0, 1.0]])
        q = p.copy()
        q[3:, 2] += 1.5
        tri = np.r_[self.face, self.face + 3]
        pairs = np.array([[0, 1]])
        b = DrivenBounds.from_motion(p, q, tri, pairs, self.mobile, 0.5)
        np.testing.assert_allclose(b.floor, 0.7)
        self.assertRaises(ValueError, Bounds, b.rows, b.floor)
        system = Projection(
            self.v[None], self.face, self.mobile, DrivenBounds.stack([b]), self.mass
        )
        d, stats = system.solve(np.zeros_like(self.v[None]))
        np.testing.assert_allclose(d[0, :, 2], 1.4, atol=0.0002)
        np.testing.assert_allclose(d[0, :, :2], 0.0, atol=0.0002)
        self.assertLess(stats["margin_shortfall_mm"], 0.0002)
        # Shared motion of skin and bone changes no relative offsets.
        both = DrivenBounds.from_motion(p, p + 5, tri, pairs, self.mobile)
        np.testing.assert_allclose(both.floor, -0.8)
        self.assertRaises(
            ValueError, DrivenBounds.from_motion, p, q, tri, pairs, self.mobile, 0
        )
        self.assertRaises(
            ValueError, DrivenBounds.from_motion, p, q[:-1], tri, pairs, self.mobile
        )
        self.assertRaises(
            ValueError, DrivenBounds, sparse.csr_matrix((2, 3)), np.ones(2)
        )
