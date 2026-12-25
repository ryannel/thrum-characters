from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from harness.pivot_frame import step, basis, differential, assume


class PivotFrame(unittest.TestCase):
    def setUp(self):
        self.camera = Lens(
            np.array([1152, 1536]),
            Rotation.from_rotvec([0.04, 0.67, -0.08]).as_matrix(),
            np.array([2.0, -27.0, 44.0]),
            5.0,
            np.array([490.0, 525.0]),
            0.0009,
        )
        self.anchor = np.array([-5.0, 15.0, -73.0])
        self.points = np.random.default_rng(42).normal(0, 40, (20, 3))

    def test_change_in_origin_is_free(self):
        c = self.camera
        ref = step(c, self.anchor, np.zeros(6))
        a, b = [q.project(self.points) for q in (c, ref)]
        np.testing.assert_allclose(a[:, :2], b[:, :2], atol=1.0e-10)
        np.testing.assert_allclose(
            a[:, 2] - b[:, 2], c.project(self.anchor)[2], atol=1.0e-10
        )

    def test_real_zoom(self):
        a = self.camera
        x = np.array([2.0, -4.0, 1.0, 3.0, 1.0, -8.0])
        b = step(a, self.anchor, x)
        self.assertAlmostEqual(b.focal / b.inverse, a.focal / a.inverse)
        np.testing.assert_array_equal(b.center, a.center)
        uv, unit, inv = basis(a, self.anchor)
        np.testing.assert_allclose(b.project(self.anchor)[:2], uv + x[:2] * unit)

    def test_derivatives(self):
        v = self.points
        n = v / np.linalg.norm(v, axis=1)[:, None]
        for c in (
            self.camera,
            Lens(self.camera.size, np.eye(3), np.zeros(3), 3.0, np.zeros(2), 0.0),
        ):
            dp, dn = differential(c, self.anchor, v, n)
            eps = 1.0e-5
            for i, d in enumerate(np.eye(6)):
                a, b = [step(c, self.anchor, s * d * eps) for s in (1.0, -1.0)]
                np.testing.assert_allclose(
                    dp[:, :, i], (a.project(v) - b.project(v)) / (2 * eps), atol=2.0e-7
                )
                np.testing.assert_allclose(
                    dn[:, :, i], n @ (a.R - b.R).T / (2 * eps), atol=2.0e-9
                )

    def test_invalid_depth(self):
        with self.assertRaises(ValueError):
            differential(
                self.camera,
                self.anchor,
                (self.anchor + 3000.0 * self.camera.R[2])[None],
            )
        with self.assertRaises(ValueError):
            step(self.camera, self.anchor, np.zeros(7))

    def test_change_in_internal_calibration(self):
        c = self.camera
        b = assume(c, self.anchor, focal_px=6500.0)
        points = (
            self.anchor + np.array([[15.0, 4.0], [-5.0, -12.0], [0.0, 0.0]]) @ c.R[:2]
        )
        np.testing.assert_allclose((c.size - 1.0) * 0.5, b.center)
        np.testing.assert_allclose(
            b.project(points)[:, :2], c.project(points)[:, :2], atol=1.0e-8
        )
        self.assertAlmostEqual(b.focal / b.inverse, 6500.0)
        q = assume(c, self.anchor, centered=False)
        np.testing.assert_allclose(
            q.project(self.points)[:, :2], c.project(self.points)[:, :2], atol=1.0e-9
        )
        with self.assertRaises(ValueError):
            assume(c, self.anchor, focal_px=50.0)
