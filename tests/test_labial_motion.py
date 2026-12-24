"""Camera direction, corner triangulation and refusal of missing sides."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.labial_motion import Outline, estimate
from harness.stage import Lens
from inspection.plane import Plane


def ellipse(side):
    n = 501
    mid = np.array([250.0, 250.0])
    R = Rotation.from_euler("y", -90.0 * side, degrees=True).as_matrix()
    lens = Lens(np.array([n, n]), R, np.zeros(3), 5.0, mid, 0.0)
    shot = SimpleNamespace(
        camera=lens,
        bearing="front" if not side else "profile",
        plane=Plane(mid, 0.2, (n, n), 0.2),
        profile=-side,
    )
    y, x = (np.mgrid[:n, :n] - 250) * 0.2
    mask = ((x - 12 * side) / (28.0 if not side else 12.0)) ** 2 + (y / 6.0) ** 2 <= 1.0
    mask[0, 0] = True
    return shot, SimpleNamespace(likely=mask, split_dice=0.99)


class OutlineTests(unittest.TestCase):
    def setUp(self):
        self.face = SimpleNamespace(L=sparse.eye(2))
        self.rings = np.zeros((2, 11, 20), int)
        self.rings[1] = 1
        self.v = np.array([[-28.0, 0.0, -13.0], [28.0, 0.0, -13.0]])
        self.views = [Outline(*ellipse(i)) for i in [0, -1, 1]]

    def test_profile_and_front(self):
        d, front = estimate(self.face, self.rings, self.v, self.views)
        self.assertAlmostEqual(front.w, 54.0, delta=2.0)
        self.assertLess(float(np.max(abs(d[:, :2]))), 1.0)
        self.assertTrue(np.all(d[:, 2] < -8.0))
        self.assertAlmostEqual(d[0, 2], d[1, 2], places=5)
        np.testing.assert_allclose(front.pos(self.v), [[22.0, 50.0], [78.0, 50.0]])

    def test_no_fake_measurement(self):
        with self.assertRaises(ValueError):
            estimate(self.face, self.rings, self.v, self.views[:1])
        with self.assertRaises(ValueError):
            estimate(self.face, self.rings, self.v, self.views[1:])
        s, a = ellipse(1)
        a.likely[:] = False
        with self.assertRaises(ValueError):
            Outline(s, a)
        p = self.views[0].target_y(np.array([[2.0, 5.0], [50.0, 12.0]]))
        self.assertTrue(np.isnan(p[0]))
        self.assertLess(abs(p[1] - 44.0), 0.8)


class VisibleMargin(unittest.TestCase):
    def test_signed_and_differentiable(self):
        from harness.aperture import Cone

        view, prob = ellipse(0)
        scope = Cone(view, prob)

        def probe(points):
            return scope.sample(scope.wet, np.array(points, dtype=float))

        p = np.array([[0.0, 0.0, 0.0], [8.0, 5.8, 1.0], [18.0, 9.0, 0.0]])
        d, g = probe(p)
        self.assertGreater(d[0], 4.0)
        self.assertLess(d[-1], -2.0)
        self.assertLess(g[1, 1], -0.55)
        self.assertTrue(np.allclose(g[:, 2], 0.0))
        for axis in np.eye(3):
            plus, _ = probe(p + axis * 0.2)
            minus, _ = probe(p - axis * 0.2)
            np.testing.assert_allclose((plus - minus) / 0.4, g @ axis, atol=0.01)

    def test_refuse_reserved_or_unusable(self):
        from harness.aperture import Cone

        s, q = ellipse(0)
        s.split = "reserve"
        with self.assertRaises(ValueError):
            Cone(s, q)
        s.split = "fit"
        for value in (True, False):
            q.likely[:] = value
            with self.assertRaises(ValueError):
                Cone(s, q)
