"""Local changes from an unrelated anatomical guide. All fixtures synthetic."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.anatomical import (
    transform,
    frame,
    transport,
    flow,
    contrast,
    correspond,
    LocalMixture,
)
from anatomical_bank import reference


class Secondary(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[-10:11, -10:11].reshape(2, -1)
        self.v = np.column_stack([x, y, 0.0 * x]) * 0.005
        i = np.arange(len(y))[(x < 10) & (y < 10)]
        self.q = i[:, None] + [0, 1, 22, 21]
        self.ones = np.ones(len(x))
        self.z = np.array([0.0, 0.0, 1.0])

    def test_foot_axis(self):
        from regional_solid import heading
        from scipy.spatial.transform import Rotation

        p = np.array([[0.0, 0.0, 0.09], [0.0, 0.16, 0.0], [0.0, 1.0, 0.0]]).repeat(
            21, axis=0
        )
        for degrees in (0.0, 89.0, -153.0):
            r = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
            self.assertAlmostEqual(heading(p @ r.T), degrees)
        with self.assertRaises(ValueError):
            heading(p * [1, 1, 0])

    def test_bone(self):
        a, b = reference("female"), reference("male")
        self.assertEqual(set(a), set(b))
        for key in a:
            r, t = transform(a[key], b[key])
            np.testing.assert_allclose(a[key] @ r + t, b[key], atol=1.0e-10)
            self.assertGreater(np.linalg.det(r), 0.0)
        with self.assertRaises(ValueError):
            frame([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        moved = transport(self.v, ["LeftArm"], self.ones[:, None], a, a)
        np.testing.assert_allclose(moved, self.v, atol=1.0e-14)

    def test_broad_translation(self):
        plane = np.broadcast_to(self.z, self.v.shape)
        result = correspond(self.v, self.q, self.v, self.v + [0, 0, 0.005], plane)
        np.testing.assert_allclose(result.gap, 0, atol=1.0e-9)
        np.testing.assert_allclose(result.aligned[:, 2], 0.005, atol=1.0e-9)
        np.testing.assert_allclose(result.confidence, 1.0, atol=1.0e-9)

    def test_highpass(self):
        flat = flow(self.v, self.q, self.ones * 0.02, self.ones, self.ones)
        np.testing.assert_allclose(flat, 0.0, atol=1.0e-8)
        np.testing.assert_allclose(
            contrast(self.v, self.q, self.ones), 0.0, atol=1.0e-8
        )
        d = self.ones * 0
        d[220] = 0.002
        y = flow(self.v, self.q, d, self.ones, self.ones)
        self.assertGreater(y[220], 0.0004)
        self.assertLess(y[220], 0.002)
        self.assertTrue(
            np.all(flow(self.v, self.q, d, self.ones, self.ones * 0.0) == 0)
        )

    def test_cross_camera(self):
        a, b = self.v[:, :2].T
        model = LocalMixture(self.v, self.q, [a, b])
        identity = sparse.eye(len(a))
        model.add("one", identity, a * 0.25 + b * 0.73, self.ones)
        model.add("two", identity, -a, self.ones)
        x = model.solve(exclude="two", noise=0.0001, bias=0.0, steps=80)
        np.testing.assert_allclose(x[:, 0], 0.25, atol=0.0002)
        np.testing.assert_allclose(x[:, 1], 0.73, atol=0.0002)
        held = model.solve(
            exclude="two", disabled=[1], noise=0.0001, bias=0.0, steps=80
        )
        np.testing.assert_array_equal(held[:, 1], 0.0)
        only = LocalMixture(self.v, self.q, [a])
        only.add("one", identity, a * 0.25 + b * 0.73, self.ones)
        np.testing.assert_allclose(
            held[:, 0], only.solve(noise=0.0001, bias=0.0, steps=80)[:, 0]
        )
        with self.assertRaises(ValueError):
            model.solve(disabled=[2])
        self.assertTrue(np.all(model.solve(exclude="one")[:, 0] == 0.0))
        with self.assertRaises(ValueError):
            model.add("one", identity, b, self.ones)


if __name__ == "__main__":
    unittest.main()
