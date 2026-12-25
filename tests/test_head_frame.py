from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.head_frame import Field, jacobian, Parameters, unit, border, silhouette
from harness.stage import Lens
from raster import sample


class NeutralFrame(unittest.TestCase):
    def setUp(self):
        self.c = Lens(
            np.array([1152, 1536]),
            Rotation.from_rotvec([0.04, 0.67, -0.08]).as_matrix(),
            np.array([2.0, -27.0, 44.0]),
            5.0,
            np.array([490.0, 525.0]),
            0.0009,
        )
        self.anchor = np.array([-5.0, 15.0, -73.0])
        rng = np.random.default_rng(42)
        self.points = rng.normal(0, 40, (20, 3))
        self.warp = Field(rng.normal(0, 20, (5, 3)), 28.0)
        self.move = rng.normal(0, 1.4, (5, 3))

    def test_normal_pullback_on_predeformed_base(self):
        v = self.points
        W, grad = self.warp.evaluate(v, True)
        n = unit(v)

        def predict(d):
            A = np.eye(3) + np.einsum("nkc,kd->ndc", grad, d)
            return v + W @ d, unit(np.einsum("ni,nij->nj", n, np.linalg.inv(A)))

        p, now = predict(self.move)
        x, m = jacobian(self.c, self.anchor, p, v, self.warp, self.move, now)
        eps = 0.0001
        for i, k in enumerate(np.eye(15)):
            a, b = [
                predict(self.move + sign * eps * k.reshape(5, 3))
                for sign in [1.0, -1.0]
            ]
            np.testing.assert_allclose(
                x[:, :, i + 6],
                (self.c.project(a[0]) - self.c.project(b[0])) / (2 * eps),
                atol=2.0e-8,
            )
            np.testing.assert_allclose(
                m[:, :, i + 6], (a[1] - b[1]) @ self.c.R.T / (2 * eps), atol=2.0e-9
            )

    def test_derivative_of_weights_and_empty_basis(self):
        v = self.points
        W, grad = self.warp.evaluate(v, True)
        self.assertTrue(np.all((W.sum(1) < 1.0) & (W.sum(1) > 0.0)))
        eps = 0.0001
        for i, k in enumerate(np.eye(3)):
            a, b = [self.warp.evaluate(v + sign * eps * k) for sign in (1.0, -1.0)]
            np.testing.assert_allclose(grad[:, :, i], (a - b) / (2 * eps), atol=2.0e-10)
        field = Field.covering(v, self.anchor, 0, 30.0)
        self.assertEqual(field.evaluate(v).shape, (len(v), 0))

    def test_contour_derivative_and_half_pixel(self):
        mask = np.zeros((100, 75), bool)
        mask[10:80, 15:55] = True
        ij, xy = border(mask)
        self.assertTrue(mask[tuple(ij)].all())
        self.assertEqual(len(xy), 220)
        line = silhouette(mask, 0.5)
        np.testing.assert_allclose(sample(line, xy)[:, 0], 0.0, atol=0.00001)
        np.testing.assert_allclose(line[38, 18], [1.75, 0.5, 0.0], atol=1.0e-5)
        np.testing.assert_allclose(line[38, 60], [-2.75, -0.5, 0.0], atol=1.0e-5)

    def test_bad_options(self):
        for v in (
            dict(direction=-1.0),
            dict(contour=0.0, depth=0.0, direction=0.0),
            dict(points=181),
            dict(sigma=np.nan),
            dict(iters=0),
        ):
            with self.assertRaises(ValueError):
                Parameters(**v)
        with self.assertRaises(ValueError):
            silhouette(np.zeros((20, 23), bool), 0.32)
