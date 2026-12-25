"""An oblique passage can be wider than every frontal slice."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.lip_channels import edges, channels
from inspection.tissue_gap import sections, channel


class Channels(unittest.TestCase):
    def setUp(self):
        y = np.array([[-3, 1, 1], [3, 1, 1], [-3, 1, -1], [3, 1, -1]], float)
        self.p = np.vstack([y, y - [0, 1.8, 0]])
        self.a = np.array([[0, 1, 2], [2, 1, 3]], np.int32)
        self.b = self.a + 4

    def test_known_width(self):
        q = channels(self.p, edges(self.a), edges(self.b), 0, [-10, 0, 10])
        self.assertTrue(len(q.x) > 10)
        np.testing.assert_allclose(q.width, 1.8)
        np.testing.assert_allclose(q.pitch, 0.0)
        np.testing.assert_allclose(q.direction[:, 1], 1.0)
        np.testing.assert_allclose(q.superior @ self.p[:, 0], q.x)
        np.testing.assert_allclose(q.inferior @ self.p[:, 0], q.x)

    def test_agrees_with_independent_cuts_and_support(self):
        p = self.p + np.random.default_rng(59).normal(size=self.p.shape) * 0.33
        for yaw in [-64.0, 0.0, 27.0, 69.0]:
            pitch = np.arange(-65.0, 66.0, 5.0)
            ref = p @ Rotation.from_euler("Y", yaw, degrees=True).as_matrix()
            z = channels(p, edges(self.a), edges(self.b), yaw, pitch, step=0.19)
            check = np.sum(((z.superior - z.inferior) @ p) * z.direction, axis=1)
            np.testing.assert_allclose(check, z.width, atol=1.0e-10)
            for x, width in zip(z.x, z.width):
                actual = channel(
                    sections(ref, self.a, x), sections(ref, self.b, x), pitch
                )
                self.assertAlmostEqual(width, float(actual.max()))
            np.testing.assert_allclose(np.linalg.norm(z.direction, axis=1), 1.0)

    def test_gap_between_patches_is_unscored(self):
        shift = [9, 0, 0]
        p = np.vstack([self.p, self.p + shift])
        a = np.vstack([self.a, self.a + 8])
        b = np.vstack([self.b, self.b + 8])
        z = channels(p, edges(a), edges(b), 0, [0.0, 20.0])
        self.assertFalse(np.any((z.x > 3) & (z.x < 6)))

    def test_invalid_inputs(self):
        for t in (self.a.astype(float), self.a[:0], self.a - 1, self.a * 0):
            with self.assertRaises(ValueError):
                edges(t)
        for kw in [
            dict(yaw=90, pitches=[0]),
            dict(yaw=22, pitches=[]),
            dict(yaw=22, pitches=[0], step=0.0),
            dict(yaw=22, pitches=[100.0]),
        ]:
            with self.assertRaises(ValueError):
                channels(self.p, edges(self.a), edges(self.b), **kw)
        with self.assertRaises(ValueError):
            channels(self.p, edges(self.a), edges(self.b + 50), 0, [0])
