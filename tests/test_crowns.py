"""Rigid dental estimates from synthetic locked cameras, with known occlusion."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.plane import Plane
from inspection.layers import footprints
from harness.crowns import Border, estimate, placement


def fixture(truth):
    shape = np.array(
        [[a, b, c] for a in [-3.0, 3.0] for b in [-5.0, 4.0] for c in [-1.6, 1.6]]
    )
    q = ConvexHull(shape).simplices
    x = np.arange(-3, 4) * 6.45
    v = np.vstack([shape + [u, 0.007 * u * u, -0.042 * u * u] for u in x])
    faces = np.vstack([q + i * 8 for i in range(len(x))])
    data = []
    for j, (bearing, angle) in enumerate(
        [("front", 0), ("right", 89), ("left", -89), ("turn", 30)]
    ):
        R = Rotation.from_euler("y", angle, degrees=True).as_matrix()
        lens = Lens(
            np.array([550, 260]), R, np.zeros(3), 9.0, np.array([275.0, 130.0]), 0.0
        )
        plane = Plane(lens.center, 1 / 9.0, (550, 260), 1 / 9.0)
        shot = SimpleNamespace(
            split="fit",
            camera=lens,
            plane=plane,
            bearing=bearing,
            action="smile" if j < 2 else "vowel",
        )
        p = placement(v, np.zeros(3), truth)
        y, x = np.ogrid[:260, :550]
        hole = (y > 114 + 10 * (j % 2)) & (y < 227) & (abs(x - 275) < 204)
        mask = (
            footprints(lens, plane, p, faces, np.ones(len(faces)), {"trim": (1,)})[
                "trim"
            ]
            & hole
        )
        data.append(Border(shot, mask, mask, mask, hole))
    return v, faces, data


class TestCrown(unittest.TestCase):
    def test_partially_visible(self):
        target = np.array([0.56, -1.23, 0.74, -0.054])
        v, t, g = fixture(target)
        result, log = estimate(g, v, t, np.zeros(3), strength=0.44)
        self.assertEqual(len(log), 15)
        np.testing.assert_allclose(result[:3], target[:3], atol=0.25)
        self.assertLess(abs(result[3] - target[3]), 0.017)
        self.assertLess(log[-1]["weighted_norm"], log[0]["weighted_norm"])
        base = placement(v, np.zeros(3), result)
        np.testing.assert_allclose(
            np.linalg.norm(base - base[0], axis=1),
            np.linalg.norm(v - v[0], axis=1),
            atol=1.0e-6,
        )

    def test_unobservable_or_held(self):
        v, t, g = fixture(np.zeros(4))
        self.assertRaises(ValueError, estimate, g[:2], v, t, np.zeros(3))
        self.assertRaises(ValueError, estimate, [g[0], g[-1]], v, t, np.zeros(3))
        self.assertRaises(ValueError, estimate, g, v, t + 3000, np.zeros(3))
        self.assertRaises(
            ValueError, placement, v, np.zeros(3), [0.0, np.inf, 0.0, 0.0]
        )
        c = g[0]
        c.shot.split = "reserved"
        self.assertRaises(
            ValueError, Border, c.shot, c.core, c.visible, c.possible, c.aperture
        )

    def test_no_drift_at_truth(self):
        v, t, g = fixture(np.zeros(4))
        result, history = estimate(g, v, t, np.zeros(3), cycles=4)
        np.testing.assert_allclose(result, np.zeros(4), atol=0.012)
