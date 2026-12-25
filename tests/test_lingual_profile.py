"""Known transverse grooves, nested supports and adverse occlusion."""

from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.lingual_profile import edge, outline, UpperEdge, coronal


def marks(w=160):
    y, x = np.mgrid[:80, :w]
    z = np.where(abs(x - w / 2) < 0.09 * w, 5, 0)
    return [(x > 8) & (x < w - 8) & (y > 20 + h + z) & (y < 67 - h) for h in (1, 0, -1)]


class Profile(unittest.TestCase):
    def test_exact_width_and_plane(self):
        a, b, c = marks()
        b[:3, 31:80] = True
        c[:4, 30:81] = True
        band = UpperEdge.from_masks(a, b, c)
        y = edge(b)
        np.testing.assert_allclose(band.dip(), [3.0, 5.0, 7.0])
        self.assertAlmostEqual(outline(y), 5.0)
        q = band.read(y)
        self.assertAlmostEqual(q["drop"], 5.0)
        self.assertEqual(q["peak"], 0.0)
        q = band.read(y + 3)
        self.assertAlmostEqual(q["drop"], 5.0)
        self.assertAlmostEqual(q["unsupported"], 2.0)

    def test_interval_contains_extremes(self):
        a, b, c = marks()
        band = UpperEdge.from_masks(a, b, c)
        for k in (0, -1):
            values = edge(b)
            values[band.column] = np.where(
                band.weights > 0,
                band.low if k == 0 else band.high,
                band.high if k == 0 else band.low,
            )
            self.assertAlmostEqual(band.read(values)["drop"], band.dip()[k])

    def test_missing_and_invalid_masks(self):
        a, b, c = marks()
        band = UpperEdge.from_masks(a, b, c)
        with self.assertRaises(ValueError):
            UpperEdge.from_masks(b, a, c)
        with self.assertRaises(ValueError):
            UpperEdge.from_masks(a & False, b, c)
        with self.assertRaises(ValueError):
            edge(b.astype(int))
        with self.assertRaises(ValueError):
            outline(edge(a & False))
        x = edge(b)
        x[band.column[0]] = np.nan
        with self.assertRaises(ValueError):
            band.read(x)

    def test_triangle_sections_recover_broad_dip(self):
        x = np.linspace(-10.0, 10.0, 21)
        top = 4.0 - np.where(abs(x) <= 2, 1.5, 0.0) + 0.1 * x
        v = np.c_[x, top, x * 0]
        q = np.vstack(
            (
                v,
                v + [0, 0, -30],
                v * [1, 0, 1] + [0, -5, 0],
                v * [1, 0, 1] + [0, -5, -30],
            )
        )
        f = np.array(
            [
                [j + i for i in row]
                for j in [*range(20), *range(42, 62)]
                for row in ([0, 1, 21], [21, 1, 22])
            ]
        )
        for scale in (0.7, 1.0, 1.4):
            rows = coronal(q * scale + [20, -13, 7], f)
            for s in rows:
                self.assertAlmostEqual(s["drop"], 1.5 * scale)
                self.assertAlmostEqual(s["width"], 20 * scale)
                self.assertAlmostEqual(s["thickness"], 7.5 * scale)
        with self.assertRaises(ValueError):
            coronal(q, f, [0])
