import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.tissue_gap import (
    closest,
    measure,
    channel,
    sections,
    margins,
    stencil,
    point,
)


class TissueGap(unittest.TestCase):
    def setUp(self):
        # Opposing patches of known width and depth with different triangulations.
        p = np.array(
            [[-2.0, 0.0, -2.0], [-2.0, 0.0, 2.0], [2.0, 0.0, 2.0], [2.0, 0.0, -2.0]]
        )
        self.p = np.vstack([p + [0.0, 0.4, 0.0], p - [0.0, 0.1, 0.0]])
        t = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 7], [5, 6, 7]])
        band = np.column_stack([np.ones(8), np.repeat([-1.0, 1.0], 4)])
        self.faces = margins(t, band)
        self.pitch = np.arange(-90.0, 91.0)

    def test_exact_width_and_no_section(self):
        a, b = [sections(self.p, t, 0.14) for t in self.faces]
        d, i, j = closest(a, b)
        self.assertAlmostEqual(d, 0.5)
        for q, k in [(a, i), (b, j)]:
            v = (stencil(q, k) @ self.p)[0]
            self.assertAlmostEqual(v[0], 0.14)
            np.testing.assert_allclose(point(q, k), v[1:], atol=1e-10)
        rec, miss = measure(self.p, self.faces, [0.0, 3.0], self.pitch)
        self.assertAlmostEqual(rec["gap"], 0.5)
        self.assertEqual(rec["pitch"], 0.0)
        self.assertAlmostEqual(rec["width"], 0.5)
        self.assertEqual(miss, dict(x=3.0))

    def test_passage_rotates_without_closing(self):
        t = np.deg2rad(40.0)
        p = self.p.copy()
        p[:, 1:] = p[:, 1:] @ np.array(
            [[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]
        )
        a, b = [sections(p, q, 0.0) for q in self.faces]
        self.assertLess(channel(a, b, [0.0])[0], 0.0)
        r = measure(p, self.faces, [0.0], self.pitch)[0]
        self.assertAlmostEqual(r["gap"], 0.5)
        self.assertEqual(r["pitch"], -40.0)
        self.assertAlmostEqual(r["width"], 0.5)
        self.assertEqual(
            measure(p + 13, self.faces, [13.0], self.pitch)[0]["pitch"], -40.0
        )

    def test_crossed_and_collapsed(self):
        p = self.p.copy()
        p[[0, 3], 1] -= 1.2
        a, b = [sections(p, t, 0.1) for t in self.faces]
        d, i, j = closest(a, b)
        self.assertEqual(d, 0.0)
        np.testing.assert_allclose(point(a, i), point(b, j), atol=1e-10)
        p[:, 1:] = 0.0
        self.assertEqual(measure(p, self.faces, [0.0], self.pitch)[0]["gap"], 0.0)
        with self.assertRaises(ValueError):
            measure(p, self.faces, [np.nan], self.pitch)
        with self.assertRaises(ValueError):
            measure(p, self.faces, [0.0], [])
        with self.assertRaises(ValueError):
            margins(self.faces[0], np.zeros((2, 2)))
