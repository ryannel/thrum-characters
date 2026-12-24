"""A change in a single modifier may collapse a quad on only one diagonal."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.layer import measure


class ModifierStress(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        self.q = np.array([[0, 1, 2, 3]])

    def read(self, w):
        return measure(self.v, w, self.q, [827])

    def test_inactive_and_rigid(self):
        self.assertEqual(self.read(self.v)["status"], "inactive")
        d = self.read(self.v + [1, 2, 3])
        self.assertEqual(d["status"], "close")
        self.assertAlmostEqual(d["affected_mm2"], 1.0)
        self.assertAlmostEqual(d["short"], 1.0)

    def test_other_diagonal_collapses(self):
        w = self.v.copy()
        w[2] = [0.51, 0.51, 0.0]
        r = self.read(w)
        self.assertAlmostEqual(r["short"], 0.02)
        self.assertEqual(r["status"], "failed")
        self.assertAlmostEqual(r["short_mm2"], 1.0)
        self.assertEqual(r["worst_short"]["nodes"], [1, 2, 3])
        self.assertEqual(r["worst_short"]["parent"], 827)
        self.assertEqual(r["reversed_mm2"], 0.0)

    def test_flip_without_compression(self):
        r = self.read(self.v * [1, -1, 1])
        self.assertEqual(r["reversed_mm2"], 1.0)
        self.assertAlmostEqual(r["short"], 1.0)
        self.assertEqual(r["status"], "failed")

    def test_bad_lineage(self):
        for tags in ([], [1, 2], [-1], [1.2]):
            with self.assertRaises(ValueError):
                measure(self.v, self.v, self.q, tags)
        with self.assertRaises(ValueError):
            self.read(self.v * np.nan)
        with self.assertRaises(ValueError):
            self.read(self.v[:-1])
