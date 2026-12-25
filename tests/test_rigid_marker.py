import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.rigid_marker import Attached, Landmarks
from harness.stage import Lens
from harness.head_frame import Field


class RigidMarker(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(413)
        self.pivot = np.array([-28.0, 1580.0, 134.0])
        self.body = rng.normal(size=(204, 3)) * [13.0, 11.0, 10.0] + self.pivot
        self.landmark = self.pivot + [0.0, 0.0, 12.0]
        self.w = Field(rng.normal(size=(5, 3)) * 28.0 + self.pivot, 32.0).evaluate(
            self.body
        )
        self.coeff = rng.normal(size=(5, 3)) * 4.0

    def test_derivative_while_following_a_surface(self):
        a = Attached(self.body, self.w)
        y, J = a.predict(self.landmark, self.coeff)
        eps = 0.0005

        def exact(z):
            b = self.body
            d = b + self.w @ z
            u, s, t = np.linalg.svd((b - b.mean(0)).T @ (d - d.mean(0)))
            return (self.landmark - b.mean(0)) @ u @ t + d.mean(0)

        np.testing.assert_allclose(y, exact(self.coeff), atol=1.0e-9)
        for i, k in enumerate(np.eye(15)):
            a, b = [
                exact(self.coeff + sign * eps * k.reshape(5, 3)) for sign in [1.0, -1.0]
            ]
            np.testing.assert_allclose(J[:, i], (a - b) / (2 * eps), atol=1.0e-7)

    def test_pixel_residual_and_exclusion(self):
        c = Lens(
            np.array([1152, 1536]),
            Rotation.from_rotvec([0.04, 0.67, -0.08]).as_matrix(),
            self.pivot,
            5.0,
            np.array([490.0, 525.0]),
            0.0009,
        )
        target = c.project(self.landmark)[:2] + [15.0, -20.0]
        group = dict(L=(np.arange(len(self.w)), self.landmark))
        marker = Landmarks(self.body, self.w, group, dict(active=dict(L=target)))
        marker.update(self.coeff * 0.0)
        x, j = marker.project("active", c, self.pivot, 0.2)
        np.testing.assert_allclose(x, [[-3.0, 4.0]], atol=1.0e-9)
        self.assertEqual(j.shape, (1, 2, 21))
        self.assertIsNone(marker.project("held", c, self.pivot, 0.2))

    def test_rigid_with_empty_basis(self):
        pt, j = Attached(self.body, self.w[:, :0]).predict(
            self.landmark, self.coeff[:0]
        )
        np.testing.assert_allclose(pt, self.landmark)
        self.assertEqual(j.shape, (3, 0))

    def test_no_degenerate_or_ambiguous_support(self):
        for bad in (self.body * [1.0, 1.0, 0.0], self.body[:-2], np.zeros((0, 3))):
            with self.assertRaises(ValueError):
                Attached(bad, self.w)
        with self.assertRaises(ValueError):
            Landmarks(self.body, self.w, dict(bad=(np.ones(6, int), self.landmark)), {})
