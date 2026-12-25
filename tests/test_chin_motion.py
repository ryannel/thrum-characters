from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.chin_motion import Support, Mandible, travel


class ChinMotion(unittest.TestCase):
    def setUp(self):
        self.v = np.random.default_rng(42).normal(size=(60, 3))
        self.upper = np.arange(20)
        self.lower = np.arange(20, 40)
        self.q = Rotation.from_rotvec([0.2, -0.01, 0.04]).as_matrix()
        self.t = [0.2, -18.0, -3.0]
        self.live = self.v.copy()
        self.live[self.lower] = self.v[self.lower] @ self.q + self.t

    def test_transport_to_free_skin(self):
        m = Mandible.from_rows(self.v, self.live, self.upper, self.lower)
        np.testing.assert_allclose(
            m.transport(self.v[40:]), self.v[40:] @ self.q + self.t, atol=1.0e-10
        )
        self.assertLess(m.residual, 1.0e-10)

    def test_reject_drift_and_mirror(self):
        for index in (0, 25):
            q = self.live.copy()
            q[index, 1] += 0.008
            with self.assertRaises(ValueError):
                Mandible.from_rows(self.v, q, self.upper, self.lower)
        q = self.live.copy()
        q[self.lower, 1] *= -1.0
        with self.assertRaises(ValueError):
            Mandible.from_rows(self.v, q, self.upper, self.lower)
        with self.assertRaises(ValueError):
            Mandible.from_rows(self.v, self.live, self.lower, self.lower)

    def sample(self, x, y, extra=0.0):
        # A chin with a rounded tip, then a background gap to the neck.
        i = np.arange(800) * 0.2
        p = np.where(i < 100.0 + y, 112.0 + x, 55.0)
        p[(i >= 18.0) & (i < 28.0)] = 127.0
        p[(i >= 48.0) & (i < 53.0)] = 129.0 + extra
        u = (i >= 100.0 + y) & (i <= 116.0 + y)
        p[u] = 96.0 + x + np.sqrt(np.maximum(0.0, 256 - (i[u] - (100.0 + y)) ** 2))
        return p / 0.2

    def test_shift_and_upper_lip_independence(self):
        a = Support.sample(self.sample(0.0, 0.0), 0.2, 120)
        b = Support.sample(self.sample(-4.0, 11.0, 6.0), 0.2, 120)
        r = travel(a, b)
        self.assertAlmostEqual(r["front"], -4.0, places=4)
        self.assertAlmostEqual(r["down"], 11.0, places=4)
        self.assertLess(r["peak"], 0.0001)
        self.assertEqual(len(r["support"]), 9)

    def test_insufficient_evidence(self):
        for x in (self.sample(0.0, 0.0)[:500], np.zeros(800), np.full(800, np.nan)):
            with self.assertRaises(ValueError):
                Support.sample(x, 0.2, 120)
