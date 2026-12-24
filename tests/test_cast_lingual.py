"""An enclosed volume can be checked without any capture or Blender scene."""

import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("proof/100-cast", "proof/83-body", "proof/98-sculpt", "pipeline")
]

from harness.lingual_volume import volume, closed, position, conserve


class Volume(unittest.TestCase):
    def setUp(self):
        self.v = 4 * np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.t = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])

    def test_signed(self):
        closed(self.t, len(self.v))
        for p in (self.v, self.v + [100.0, 200.0, 300.0]):
            self.assertAlmostEqual(volume(p, self.t), 64 / 6)
            self.assertAlmostEqual(volume(p, self.t[:, ::-1]), -64 / 6)
        with self.assertRaises(ValueError):
            closed(self.t[:3], 4)
        f = self.t.copy()
        f[1] = f[1, ::-1]
        with self.assertRaises(ValueError):
            closed(f, 4)

    def test_restore(self):
        band = np.array([0.0, 1.0, 1.0, 1.0])
        altered = conserve(self.v, self.t, 12.0, band)
        self.assertAlmostEqual(volume(altered, self.t), 12.0, places=7)
        np.testing.assert_array_equal(altered[0], self.v[0])

    def test_controls(self):
        v = self.v
        d = dict(
            Basis=v,
            jawOpen=v,
            tongueOut=3 * v,
            opening_mid=0.22 * v,
            extension_mid=0.41 * v,
        )
        np.testing.assert_allclose(position(d, 0.5, 0.0), 1.72 * v)
        np.testing.assert_allclose(position(d, 0.5, 1.0), 4.5 * v)
        np.testing.assert_allclose(position(d, 0.0, 0.0), v)
        with self.assertRaises(ValueError):
            position(d, 0.0, -1.0)
