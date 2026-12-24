"""Motion audit tests use synthetic, unit-aware closed surfaces."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.kinetics import (
    center,
    sealed,
    support,
    along,
    area,
    joint_angle,
    percentile,
)
from inspection.volume import Partition

# A bipyramid. The shared cut is a square on z = 0. Shift the shape away
# from the origin to catch open surfaces or incorrectly oriented seams.
V = np.array(
    [
        [100.0, 0.0, 0.0],
        [0, 100, 0],
        [-100, 0, 0],
        [0, -100, 0],
        [0, 0, 150],
        [0, 0, -300],
    ]
)
T = np.array(
    [[i, (i + 1) % 4, 4] for i in range(4)] + [[(i + 1) % 4, i, 5] for i in range(4)]
)
ID = ["north"] * 4 + ["south"] * 4


class ClosedSkin(unittest.TestCase):
    def test_signed_volume(self):
        self.assertTrue(sealed(T))
        offset = np.array([800.0, 19.0, 500.0])
        c, l = center(V, T, np.zeros(3))
        self.assertAlmostEqual(l, 3)
        cp, lp = center(V + offset, T, np.ones(3))
        self.assertAlmostEqual(lp, 3)
        np.testing.assert_allclose(c, cp - offset, atol=1.0e-8)
        self.assertFalse(sealed(T[1:]))
        self.assertFalse(sealed(np.vstack([T, T])))
        flip = T.copy()
        flip[6] = flip[6, ::-1]
        self.assertFalse(sealed(flip))
        with self.assertRaises(ValueError):
            Partition.from_mesh(V, flip, ID)

    def test_motion(self):
        p = Partition.from_mesh(V, T, ID)
        r = Rotation.from_rotvec([1.37, 0.78, -1.1])
        moved = r.apply(V) + [540.0, 280.0, 810.0]
        for v in V, moved:
            a = p.measure(v)
            self.assertAlmostEqual(a["north"], 1)
            self.assertAlmostEqual(a["south"], 2)
        v = V.copy()
        v[4, 2] *= 0.72
        v[5, 2] *= 1.14
        a = p.measure(v)
        self.assertAlmostEqual(a["north"], 0.72)
        self.assertAlmostEqual(a["south"], 2.28)
        self.assertAlmostEqual(sum(a.values()), 3)
        with self.assertRaises(ValueError):
            p.measure(moved[:-1])
        with self.assertRaises(ValueError):
            Partition.from_mesh(V, T, ["wrong"] + ID[1:])

    def test_separate_rings(self):
        v = np.vstack([V, V + [400, 0, 30]])
        t = np.vstack([T, T + len(V)])
        p = Partition.from_mesh(v, t, ID * 2)
        self.assertEqual(len(p.caps), 2)
        self.assertAlmostEqual(p.measure(v)["south"], 4)

    def test_footprint(self):
        pts = np.array([[-2.0, 0, 0], [2.0, 0, 0], [2.0, 0, 2], [-2.0, 0, 2]])
        self.assertAlmostEqual(support(pts, slice(None), [0.0, 10.0, 1.0]), 1.0)
        self.assertAlmostEqual(support(pts, slice(None), [5.0, 10.0, 1.0]), -3.0)
        self.assertIsNone(support(pts, slice(1), [0.0, 10.0, 1.0]))

    def test_scales(self):
        a, b = along(V[[1, 4, 0]], V[[1, 4]])
        self.assertEqual(a[0], 0.0)
        self.assertEqual(a[1], 1.0)
        self.assertEqual(b[1], 0.0)
        self.assertAlmostEqual(joint_angle(V[0], V[1]), 90.0)
        self.assertAlmostEqual(joint_angle(V[1], -V[1]), 180.0)
        self.assertAlmostEqual(area(V, T).sum() * 4, area(V * 2, T).sum())
        self.assertAlmostEqual(
            percentile(
                np.array([1.0, 20.0, 1.0, 1.0]),
                np.array([10.0, 0.15, 10.0, 10.0]),
                0.99,
            ),
            1.0,
        )
        with self.assertRaises(ValueError):
            percentile(np.ones(6), np.zeros(6), 0.5)
