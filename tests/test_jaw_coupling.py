from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.jaw_coupling import estimate, correction
from inspection.chin_motion import Mandible


class JawCoupling(unittest.TestCase):
    def reading(self, dy, dz, side=1):
        m = np.array([[0.15 * side, 0.03, 0.94], [-0.12, -0.98, 0.061]])
        a = np.radians(np.arange(5.0, 90.0, 10.0))
        y = np.c_[np.cos(a), np.sin(a)] @ m @ [0, dy, dz]
        base = np.linspace(7.0, 10.0, len(a))
        return m, base + y, base

    def test_equal_weight_per_photo(self):
        a, b = self.reading(1.0, 2.0), self.reading(2.0, 2.0, -1)
        v, r = estimate([[a] * 7, [b]])
        np.testing.assert_allclose(v, [0.0, 1.5, 2.0], atol=1.0e-10)
        self.assertEqual(len(r), 2)

    def test_reserve_extreme_directions(self):
        j, o, s = self.reading(-0.6, 0.7)
        o[[0, -1]] += 40
        np.testing.assert_allclose(
            estimate([[(j, o, s)]])[0], [0.0, -0.6, 0.7], atol=1.0e-10
        )
        o[5] += 40
        with self.assertRaises(ValueError):
            estimate([[(j, o, s)]])

    def test_ambiguity_and_bad_inputs(self):
        a, b = self.reading(1.0, -0.7), self.reading(2.0, 4.0)
        for x in (
            [],
            [[]],
            [[a, b]],
            [[a], [b]],
            [[self.reading(11.0, 1.0)]],
            [[(np.zeros((2, 3)), a[1], a[2])]],
            [[(b[0], np.zeros(8), a[2])]],
        ):
            with self.assertRaises(ValueError):
                estimate(x)

    def test_hold_upper_ring_and_bound_deformation(self):
        # A regular chin-shaped patch attached to a stationary mouth rim.
        x, y = np.meshgrid(np.linspace(-57, 57, 20), np.linspace(-2, -84, 22))
        pts = np.c_[
            x.ravel(), y.ravel(), (-0.006 * x**2 - 0.006 * (y + 36) ** 2 - 3.0).ravel()
        ]
        ix = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        faces = np.r_[np.c_[ix, ix + 1, ix + 20], np.c_[ix + 1, ix + 21, ix + 20]]
        jaw = Mandible(np.eye(3), np.zeros(3), np.array([0.0, -12.0, -4.0]), 0.0, 0.0)
        live = jaw.transport(pts)
        locked = pts[:, 1] > -13
        ids = np.flatnonzero((abs(pts[:, 0]) < 8) & (abs(pts[:, 1] + 36) < 7))
        d, log = correction(
            pts,
            live,
            jaw,
            63.0,
            np.zeros(3),
            locked,
            faces,
            observation=(ids, np.array([0.0, 2.0, 4.0])),
            limit=0.35,
            mix=1.0,
        )
        self.assertGreater(d[ids, 2].mean(), 3.0)
        self.assertLess(log["max_gradient"], 0.36)
        np.testing.assert_array_equal(d[locked], 0.0)
        with self.assertRaises(ValueError):
            correction(
                pts,
                live,
                jaw,
                63.0,
                np.zeros(3),
                locked,
                faces,
                observation=(np.flatnonzero(locked), np.zeros(3)),
            )
