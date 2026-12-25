from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.edge_triangulation import Plane
from inspection.shared_support import probe


def plane(y, angle):
    lens = Lens(
        np.array([140, 180]),
        Rotation.from_rotvec([angle, y, 0.09]).as_matrix(),
        np.zeros(3),
        4.5,
        np.array([70.0, 90.0]),
        0.003,
    )
    return Plane(lens, np.array([[1.0, -0.12, 1.0], [0.12, 1.0, -5.0]]))


class Joint(unittest.TestCase):
    def setUp(self):
        self.v = plane(0.0, 0.0)
        self.p = [plane(0.4, 0.1), plane(-0.6, 0.2)]
        self.origin = np.zeros(3)
        self.x = np.random.default_rng(42).uniform(-4.0, 4.0, (21, 3))
        self.xy = self.v.project(self.x)

    @staticmethod
    def target(p, x):
        pix = np.rint(p.project(x)).astype(int)
        m = np.zeros((180, 140), bool)
        m[pix[:, 1], pix[:, 0]] = True
        return p, m, 0.2

    def test_cells_contain_known_motion_even_with_coarse_samples(self):
        rows = [self.target(f, self.x) for f in self.p]
        for spacing in [0.05, 0.51, 1.7]:
            q = probe(
                self.v, self.xy, rows, self.origin, 12.0, spacing=spacing, batch=6
            )
            self.assertTrue((q.lower <= 1.0e-7).all())
            np.testing.assert_allclose(self.v.project(q.nearest), self.xy, atol=1.0e-9)
            self.assertTrue(
                np.all(
                    q.upper <= np.max(q.speed, axis=1) * spacing * 0.5 + 0.2 * 2**-0.5
                )
            )

    def test_disjoint_depths_can_each_be_individually_supported(self):
        xy = self.xy[:1]
        x, d = self.v.rays(xy)
        rows = [self.target(f, x + i * d) for i, f in zip([-6.0, 6.0], self.p)]
        q = probe(self.v, xy, rows, self.origin, 12.0)
        self.assertTrue((q.individual < 1.0e-8).all())
        self.assertGreater(q.lower[0], 1.85)
        self.assertTrue((q.lower <= q.upper).all())
        self.assertAlmostEqual(
            q.lower[0], probe(self.v, xy, rows[::-1], self.origin, 12.0).lower[0]
        )

    def test_unusable_views(self):
        for obs in [
            [],
            [(self.v, np.zeros((2, 2), bool), 0.2)],
            [(self.v, np.ones((4, 4)), 0.2)],
        ]:
            with self.assertRaises(ValueError):
                probe(self.v, self.xy, obs, self.origin, 5.0)
        with self.assertRaises(ValueError):
            probe(self.v, self.xy, [self.target(self.v, self.x)], self.origin, -5.0)
