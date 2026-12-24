"""Known wall thickness at rest and in motion on a two-sided test patch."""

import unittest
import sys
from pathlib import Path
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.labial_shell import Band, intersect, soft


def chart():
    # The centre line belongs to both sides, the normal points out (+z).
    ids = np.arange(11 * 39).reshape(11, 39)
    B = np.stack([ids[:, 19::-1], ids[:, 19:]])
    outer = np.stack(
        [
            np.tile(np.arange(-19, 20), 11),
            np.repeat(np.arange(11), 39),
            np.zeros(ids.size),
        ],
        axis=1,
    )
    inner = np.array(
        [
            [-22.0, -3.0, -5.0],
            [22.0, -3.0, -5.0],
            [22.0, 13.0, -5.0],
            [-22.0, 13.0, -5.0],
        ]
    )
    points = np.vstack([outer, inner])
    q = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], 2).reshape(
        -1, 4
    )
    q = np.vstack([q, np.arange(ids.size, ids.size + 4)])
    wall = np.arange(len(q)) == len(q) - 1
    return B, q, wall, sparse.eye(len(points), format="csr"), points


class Lip(unittest.TestCase):
    def setUp(self):
        self.b, self.q, self.wall, self.L, self.rest = chart()
        self.sp = Band(self.b, self.q, self.wall, self.L, self.rest)
        self.mobile = np.arange(len(self.rest)) < len(self.rest) - 4

    def test_signed_material_thickness(self):
        data = self.sp.stats(self.rest)
        self.assertEqual(self.sp.unique.sum(), 234)
        self.assertEqual(data["upper"]["sites"], 78)
        for group in data.values():
            np.testing.assert_allclose(group["depth"], 5)
            np.testing.assert_allclose(group["volume"], 1)
        thin = self.rest.copy()
        thin[-4:, 2] = -2.5
        thin[:, 0] *= 2.0
        for group in self.sp.stats(thin).values():
            np.testing.assert_allclose(group["depth"], 2.5)
            np.testing.assert_allclose(group["volume"], 1.0)
            np.testing.assert_allclose(group["area"], 2.0)
            np.testing.assert_allclose(group["thickness"], 0.5)
        thin[-4:, 2] = 1.0
        for group in self.sp.stats(thin).values():
            self.assertEqual(group["reversed"], group["sites"])
            self.assertLess(group["volume"][1], 0)

    def test_material_frame(self):
        R = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        p = self.rest @ R + np.array([0.5, 6.8, -42.0])
        t, a, n, d = self.sp.data(p)
        np.testing.assert_allclose(t, 5.0)
        np.testing.assert_allclose(a, 1.0)
        np.testing.assert_allclose(d, n * 5, atol=1.0e-9)
        self.assertRaises(ValueError, self.sp.stats, p[:-1])

    def test_pressure_direction_and_gradient(self):
        flat = self.rest.copy()
        flat[-4:, 2] = -3.0
        A, y = self.sp.constrain(flat, self.mobile, np.zeros_like(flat), aim=1.0)
        self.assertTrue(np.all(y > 0))
        inward = np.tile([0.0, 0.0, -1.0], self.mobile.sum())
        self.assertTrue(np.all(A @ inward < 0))
        A, y = soft(self.sp, self.rest, self.rest, self.mobile, np.zeros_like(flat))
        self.assertTrue(np.isfinite(A.data).all())
        self.assertEqual(A.shape, (len(y), self.mobile.sum() * 3))
        # Rigidly translating the whole surface must leave the response unchanged.
        U, z = soft(
            self.sp, self.rest, self.rest + 5.0, self.mobile, np.zeros_like(flat)
        )
        np.testing.assert_allclose(A.data, U.data, atol=1.0e-8)
        np.testing.assert_allclose(y, z, atol=1.0e-8)

    def test_missed_lining(self):
        v = self.rest.copy()
        v[-4:, 2] = 7.0
        self.assertRaises(ValueError, Band, self.b, self.q, self.wall, self.L, v)
        v[-4:, 2] = -5.0
        v[[-3, -2], 0] = 16.4
        band = Band(self.b, self.q, self.wall, self.L, v)
        self.assertEqual(len(band.idx), 222)
        self.assertTrue(np.isinf(band.full).any())
        self.assertTrue((band.H >= -1.0e-7).all())
        self.assertRaises(ValueError, intersect, v, v, self.q[:, :3], v)
        self.assertRaises(
            ValueError, Band, self.b, self.q, ~(self.wall | ~self.wall), self.L, v
        )


if __name__ == "__main__":
    unittest.main()
