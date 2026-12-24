"""Paired projections of the same rigid objects, without a shared landmark."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.paired_edges import compare_edges, polygon, ranking


class Pair(unittest.TestCase):
    def setUp(self):
        self.a = {}
        self.b = {}
        rng = np.random.default_rng(108)
        for i in range(8):
            # Two cameras share the vertical axis after undoing in-plane roll.
            p = rng.normal(size=(90, 3)) * [4.0, 7.0, 3.0]
            p += [i * 13 - 49.0, float((i % 3) * 7.0 - 5.0), 0.5 * (i - 3) ** 2]
            side = np.stack([0.75 * p[:, 0] + 0.66 * p[:, 2], p[:, 1]], axis=1)

            def turn(uv, deg):
                co, si = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
                return uv @ [[co, si], [-si, co]]

            self.a[i] = turn(p[:, :2], 4.0)
            self.b[i] = turn(side, -7.0) * 1.12 + [12.0, 2.0]

    def test_exact(self):
        r = compare_edges(self.a, self.b)
        self.assertAlmostEqual(r["predicted"], 0.0, places=7)
        self.assertEqual(r["joint"]["angle"], [-4.0, 7.0])
        self.assertAlmostEqual(r["joint"]["scale"], 1.12)
        self.assertEqual(r["limits"], 0)

    def test_omitted_error_no_leakage(self):
        self.b[4][:, 1] += 14.0
        r = compare_edges(self.a, self.b)
        fold = r["folds"][4]
        self.assertEqual(fold["angle"], [-4.0, 7.0])
        self.assertAlmostEqual(fold["scale"], 1.12)
        self.assertTrue(np.all(np.abs(r["held"][4]) > 13.0))
        self.assertGreater(r["predicted"], r["fitted"])

    def test_extent_and_bad_group(self):
        m = np.zeros((36, 63), bool)
        m[3:12, 4:15] = True
        p = polygon(m, 1.5)
        np.testing.assert_allclose(np.ptp(p, 0), [15.0, 12.0])
        with self.assertRaises(ValueError):
            polygon(~(m | ~m))
        with self.assertRaises(ValueError):
            compare_edges(self.a, {0: self.b[0]})
        with self.assertRaises(ValueError):
            compare_edges(self.a, self.b, max_angle=90.0)
        self.b[4][1, 0] = np.inf
        with self.assertRaises(ValueError):
            compare_edges(self.a, self.b)

    def test_rank_includes_substitutions(self):
        d = ranking([[1, 2, 2], [4, 3, 2], [4, 2, 2]])
        self.assertEqual(d["wins"], 1)
        self.assertEqual(d["advantage"], [1, -1, 0])
        with self.assertRaises(ValueError):
            ranking([[1.0, np.nan], [3.0, 1.0]])
