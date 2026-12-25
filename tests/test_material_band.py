import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.material_band import Chart


class MaterialBand(unittest.TestCase):
    def setUp(self):
        x, y = np.meshgrid(np.linspace(0, 4, 9), np.linspace(0, 4, 9))
        p = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        indices = np.arange(len(p)).reshape(x.shape)
        i = indices[:-1, :-1].ravel()
        t = np.vstack([np.c_[i, i + 1, i + 9], np.c_[i + 1, i + 10, i + 9]])
        self.p = np.vstack([p, p + [0, 0, 0.001]])
        self.t = np.vstack([t, t + len(p)])
        self.chart = Chart(self.p, self.t)
        self.ok = np.ones(len(self.p), bool)

    def test_surface_and_support(self):
        f = np.where(self.p[:, 2, None] > 0.0, 2.0, -3.0)
        ok = self.ok.copy()
        ok[[3, 13, 121, 150]] = False
        a = self.chart.blur(np.where(ok[:, None], f, np.nan), ok, 1.0)
        np.testing.assert_allclose(a.value, f, atol=1.0e-8)
        self.assertTrue(np.all(a.support[~ok] < 0.98))
        ok[:81] = False
        a = self.chart.blur(f, ok, 0.6)
        np.testing.assert_array_equal(a.support[:81], 0.0)
        np.testing.assert_array_equal(a.value[:81], 0.0)

    def test_scale_and_alternation(self):
        f = np.c_[np.arange(len(self.p)) % 2 - 0.5, self.p[:, 0]]
        fine = self.chart.blur(f, self.ok, 0.4)
        broad = self.chart.blur(f, self.ok, 2.0)
        self.assertGreater(np.std(fine.value[:, 0]), np.std(broad.value[:, 0]))
        self.assertGreater(np.std(fine.difference(broad).value[:, 0]), 0.02)
        other = Chart(self.p * 3.0 + 4.0, self.t).blur(f, self.ok, 1.2)
        np.testing.assert_allclose(other.value, fine.value, atol=1.0e-9)
        np.testing.assert_allclose(other.spacing, 3 * fine.spacing, atol=1.0e-9)
        with self.assertRaises(ValueError):
            fine.difference(other)

    def test_malformed_data(self):
        for tri in (self.t[:0], self.t + 1, self.t.astype(float), self.t * 0):
            with self.assertRaises(ValueError):
                Chart(self.p, tri)
        for width in (-1.0, 0.0, np.inf):
            with self.assertRaises(ValueError):
                self.chart.blur(self.p, self.ok, width)
        with self.assertRaises(ValueError):
            self.chart.blur(self.p * np.nan, self.ok, 1.2)
