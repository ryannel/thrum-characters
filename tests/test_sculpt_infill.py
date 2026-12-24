"""Synthetic fixtures. No archived views, weights or Blender files needed."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.infill import measure, queries, extend, clearance
from withhold import split
from target import CHECK, FIT


class Fake:
    def scatter(self, v, n, f):
        valid = (v[:, 0] < 0.040).astype(float)
        return n.copy(), valid, valid * 0, valid, None

    def contours(self, v, n, f):
        a = np.flatnonzero(v[:, 1] == 0.0)
        x = sparse.eye(len(v), format="csr")[a]
        return x, np.zeros(len(a)), np.ones(len(a))


class Infill(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:12, :12].reshape(2, -1)
        self.v = np.column_stack([x, y, x * 0.0]).astype(float) * 0.012
        ids = np.arange(len(y))[(x < 11) & (y < 11)]
        self.q = ids[:, None] + [0, 1, 13, 12]
        self.hint = np.ones(len(x))
        self.motion = (y < 11).astype(float)
        self.m = measure(self.v, self.q, self.motion, [Fake()])

    def test_partition(self):
        self.assertEqual(split(["front"]), [k for k in FIT if k != "front"])
        for bad in ([], ["left"], ["front", "front"], list(FIT), ["front", *CHECK]):
            with self.assertRaises(ValueError):
                split(bad)

    def test_unchanged(self):
        for w in [np.zeros(len(self.v)), self.hint]:
            actual, d = extend(self.v, self.q, self.m, w * 0.01, 1 - w)
            np.testing.assert_array_equal(actual, self.v)
            np.testing.assert_array_equal(d, 0.0)

    def test_confident_vertices_are_fixed(self):
        y, d = extend(self.v, self.q, self.m, 0.010 * self.hint, self.hint)
        fixed = (self.m.missing == 0) | (self.motion == 0) | (self.v[:, 1] == 0)
        np.testing.assert_array_equal(y[fixed], self.v[fixed])
        np.testing.assert_allclose(y, self.v + self.m.n * d[:, None], atol=1.0e-12)
        self.assertGreater(d.max(), 0.005)
        self.assertLessEqual(np.abs(d).max(), 0.013)

    def test_neighbourhood_clearance(self):
        v = self.v.copy()
        n = self.m.n.copy()
        k = len(v) - 1
        v[k] = v[0] + [0, 0, 0.002]
        n[k] *= -1
        a = clearance(v, n, self.hint, self.m.diff)
        self.assertEqual(a[0], 0.0)
        self.assertEqual(a[1], 0.0)
        self.assertEqual(a[k], 0.0)
        self.assertEqual(a[72], 1.0)

    def test_alignment(self):
        y = self.v.copy()
        other = y + [0, 0, 0.006]
        disp = queries(y, self.q, other, self.m.n, self.m)
        np.testing.assert_allclose(disp[:, 2], 0.006, atol=0.0002)
        np.testing.assert_allclose(disp[:, :2], 0, atol=1.0e-10)
        np.testing.assert_array_equal(y, self.v)
        opposite = queries(y, self.q, other, -self.m.n, self.m)
        np.testing.assert_array_equal(opposite, 0.0)

    def test_contract(self):
        with self.assertRaises(ValueError):
            measure(self.v, self.q, self.motion, [])
        with self.assertRaises(ValueError):
            queries(self.v, self.q, self.v[:7], self.m.n[:7], self.m)
        with self.assertRaises(ValueError):
            extend(self.v, self.q, self.m, self.hint, self.hint, radius=0.0)
        with self.assertRaises(ValueError):
            extend(self.v, self.q, self.m, np.full_like(self.hint, np.nan), self.hint)


if __name__ == "__main__":
    unittest.main()
