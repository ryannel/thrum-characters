"""An extraordinary closed cage exercises repeated surface compensation."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.limit_fit import Limit, material_points


class LimitCage(unittest.TestCase):
    def setUp(self):
        self.v = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1.0],
            ]
        )
        self.q = np.array(
            [
                [3, 2, 1, 0],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ]
        )
        self.s = Limit(len(self.v), self.q)

    def test_limit_sites_and_first_ring(self):
        self.assertEqual(len(self.s.faces), 96)
        self.assertEqual(self.s.surface.shape, (98, 8))
        direct = self.s.L @ self.v
        np.testing.assert_allclose(self.s.apply(self.v, 0)[:8], direct)
        moved = self.s.apply(self.v, 1)
        self.assertLess(
            np.linalg.norm(moved[:8] - self.v), np.linalg.norm(direct - self.v)
        )
        np.testing.assert_allclose(
            self.s.apply(self.v, 0.5), 0.5 * (self.s.apply(self.v, 0) + moved)
        )

    def test_motion_commutes(self):
        r = Rotation.from_rotvec([0.2, -0.5, 0.4]).as_matrix()
        p = self.v
        d = np.linspace(0.2, 0.8, len(p))
        a = np.array([109, 1407, -180])
        out = self.s.apply(p, d)
        np.testing.assert_allclose(
            self.s.apply(p @ r + a, d), out @ r + a, atol=1.0e-10
        )
        extra = p.copy()
        extra[5] += [0.2, -0.1, 0.7]
        np.testing.assert_allclose(
            self.s.apply(0.34 * p + 0.66 * extra, d),
            0.34 * out + 0.66 * self.s.apply(extra, d),
            atol=1.0e-10,
        )

    def test_reject_broken_topology(self):
        for f in (self.q[:-1], self.q.astype(float), self.q[:, :3], self.q * 0):
            with self.assertRaises(ValueError):
                Limit(8, f)
        for k in (np.nan, -0.01, 1.1, np.ones((9,))):
            with self.assertRaises(ValueError):
                self.s.apply(self.v, k)
        with self.assertRaises(ValueError):
            self.s.apply(self.v, 0, 15)

    def test_drawn_diagonals_not_bilinear(self):
        a, b, c, d = self.q.T
        m = material_points(self.s, np.r_[np.c_[a, b, c], np.c_[c, d, a]])
        n = material_points(self.s, np.r_[np.c_[d, a, b], np.c_[b, c, d]])
        x = self.v.copy()
        x[7] += [0.3, 0.4, 0.7]
        z = 8 + 12 + 0
        np.testing.assert_allclose(
            m.getrow(z).toarray()[0, [3, 2, 1, 0]], [0.5, 0, 0.5, 0]
        )
        np.testing.assert_allclose(
            n.getrow(z).toarray()[0, [3, 2, 1, 0]], [0, 0.5, 0, 0.5]
        )
        self.assertGreater(abs(m @ x - n @ x).max(), 0.3)
        f = np.r_[np.c_[a, b, c], np.c_[c, d, a]]
        f[0, 0] = 6
        with self.assertRaises(ValueError):
            material_points(self.s, f)
