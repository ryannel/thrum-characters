"""Light integration and multi-view estimates on analytic geometry."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.horizon import sphere, sky
from harness.vestibule import axes, displacement


class NasalGuides(unittest.TestCase):
    def test_sky(self):
        rays = sphere(48)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)
        np.testing.assert_allclose(rays.mean(0), 0.0, atol=0.01)
        v = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0], [0, 0, 0]], float)
        t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
        n = np.tile([0.0, 0.0, 1.0], (len(v), 1))
        exposed = sky(v, t, n, directions=32, sky=0.0)
        np.testing.assert_allclose(exposed, 1.0, atol=0.01)
        v = np.vstack((v, v + [0.0, 0.0, 1.0]))
        n = np.vstack((n, n))
        below = sky(v, np.vstack((t, t + 5)), n, directions=32, sky=0.0)
        self.assertLess(below[4], 0.25)
        self.assertGreater(below[-1], 0.98)

    def test_tilt(self):
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ring = np.column_stack([4 * np.cos(a), np.zeros_like(a), 5 * np.sin(a)])
        normal = axes(ring, 1)
        self.assertLess(normal[2], 0.0)
        self.assertGreater(normal[1], 0.81)
        with self.assertRaises(ValueError):
            axes(np.zeros((12, 3)), 1)

    def test_two_views(self):
        d = np.array([-0.62, 1.3, 1.2])
        for sign in (-1, 1):
            samples = []
            for key, angle in (("front", 0.0), ("side", 90.0), ("oblique", 45.0)):
                R = Rotation.from_euler("y", angle, degrees=True).as_matrix()
                xy = (R @ d)[:2] * [sign, 1.0]
                samples.append(dict(sign=sign, target=xy, r=R, key=key, trust=1.0))
            np.testing.assert_allclose(displacement(samples, sign), d, atol=0.19)
            with self.assertRaises(ValueError):
                displacement(samples[1:], sign)
            with self.assertRaises(ValueError):
                displacement(samples + samples, sign)
