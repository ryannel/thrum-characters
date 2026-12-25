"""Known opposing wedge surfaces, including irregular triangles."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.proximal_fit import ProximalFit
from harness.proximal_shape import qualities, safe
from harness.crown_chain import split
from inspection.proximal import Facing


class ContactBandTest(unittest.TestCase):
    def setUp(self):
        y, z = np.mgrid[0:11, -2:3]
        y, z = y.ravel().astype(float), z.ravel().astype(float)
        y[(z == 0) & (y == 4)] = 3.08
        x = 0.045 + 0.033 * (10 - y) + 0.045 * z**2
        one = np.column_stack([-x, -y, z])
        self.p = np.vstack([one, one * [-1.0, 1.0, 1.0], [100, 100, 100]])
        ii = np.array([5 * i + j for i in range(10) for j in range(4)])
        self.a = np.vstack([ii[:, None] + v for v in ([0, 1, 6], [0, 6, 5])])
        self.b = self.a + len(one)

    def test_correct_edge_without_moving_gum_or_neighbours(self):
        f = ProximalFit(self.p, self.a, self.b)
        d = f.solve([0.18, 0.24, 0.3])
        self.assertGreater(np.linalg.norm(d, axis=1).max(), 0.12)
        np.testing.assert_array_equal(d[-1], 0.0)
        np.testing.assert_array_equal(d[self.p[:, 1] < -6.5], 0.0)
        self.assertTrue(
            safe(qualities(self.p, self.p + d, np.vstack([self.a, self.b])))
        )
        p = self.p + d
        i, j = [np.unique(t) for t in (self.a, self.b)]
        n, g = split(p[i], p[j])
        self.assertGreaterEqual(g, 0.035 - 1.0e-6)
        g1 = Facing.locate(p[i], p[j], n, up=[0, -1.0, 0.0]).scan(
            p, self.a, self.b, step=0.048
        )
        self.assertLess(g1.gaps[48:56].min(), f.scan.gaps[48:56].min() * 0.6)
        np.testing.assert_array_equal(f.solve([0.2, 0.25], soft=0.0), 0.0)

    def test_rotated_and_translated_in_world(self):
        v = self.p
        R = Rotation.from_rotvec([0.38, -0.72, 0.1]).as_matrix()
        a = ProximalFit(v, self.a, self.b)
        b = ProximalFit(v @ R + [200.0, 1755.0, -88.0], self.a, self.b, up=-R[1])
        np.testing.assert_allclose(
            a.solve([0.21, 0.28]) @ R, b.solve([0.21, 0.28]), atol=2.0e-4
        )

    def test_refuse_malformed_input(self):
        with self.assertRaises(ValueError):
            ProximalFit(self.p, self.a, self.a)
        with self.assertRaises(ValueError):
            ProximalFit(self.p * 0.1, self.a, self.b)
        f = ProximalFit(self.p, self.a, self.b)
        for x in ([], [0.62], [float("nan")]):
            with self.assertRaises(ValueError):
                f.solve(x)
        for kw in [
            dict(margin=-0.2),
            dict(soft=1.5),
            dict(width=0.0),
            dict(bias=np.nan),
        ]:
            with self.assertRaises(ValueError):
                f.solve([0.25], **kw)
