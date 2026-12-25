from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.screen_moments import Boundary


class MomentTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((151, 200))
        self.shape = (((x - 80) / 64) ** 2 + ((y - 72) / 45) ** 2 < 1.0) & (
            (x - 62) ** 2 + (y - 82) ** 2 > 121
        )

    def test_flux_conserves_area_and_tracks_rigid_translation(self):
        for m in (self.shape, self.shape.T):
            b = Boundary.grid(m, 0.13)
            _, J = b.variation(m)
            np.testing.assert_allclose(
                (J @ b.outward)[:3], [[0, 0], [1, 0], [0, 1]], atol=1.0e-10
            )
            np.testing.assert_allclose((J @ b.outward)[3:], 0.0, atol=0.03)

    def test_dilation_pressure_on_inner_and_outer_boundaries(self):
        m = self.shape
        b = Boundary.grid(m, 0.13)
        values, J = b.variation(m)
        u = b.at - values[1:3]
        speed = (u * b.outward).sum(1)
        net = J @ speed
        self.assertAlmostEqual(net[0], 2 * values[0], places=8)
        np.testing.assert_allclose(net[1:3], 0.0, atol=1.0e-10)
        # Discrete hard tails are only approximated by a smooth derivative.
        np.testing.assert_allclose(net[3:], values[3:], rtol=0.1)

    def test_refuse_truncated_or_empty_region(self):
        with self.assertRaises(ValueError):
            Boundary.grid(~self.shape, 0.13)
        with self.assertRaises(ValueError):
            Boundary.grid(self.shape & False, 0.13)
        b = Boundary.grid(self.shape, 0.13)
        with self.assertRaises(ValueError):
            b.variation(~self.shape)
        with self.assertRaises(ValueError):
            b.variation(self.shape, tail=0.0)

    def test_fixed_camera_edge_has_no_flux(self):
        a = np.zeros((21, 21), bool)
        a[5:15, :10] = True
        with self.assertRaises(ValueError):
            Boundary.grid(a, 0.16)
        b = Boundary.grid(a, 0.16, allow_crop=True)
        _, J = b.variation(a)
        # Translation rightwards lengthens the visible strip at constant height.
        np.testing.assert_allclose((J @ b.outward)[0], [1.6, 0.0], atol=1.0e-10)
