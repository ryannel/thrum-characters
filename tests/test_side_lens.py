"""Neutral optical registration must be independent of the expression and mouth."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from harness.side_lens import shifted, yaw, UpperFace, objective
from raster import raster


def view(angle=76.0, inverse=0.001):
    R = Rotation.from_euler("y", -angle, degrees=True).as_matrix()
    return Lens(
        np.array([260, 260]),
        R,
        np.array([0.0, 1530.0, -23.0]),
        2.0,
        np.array([129.5, 129.5]),
        inverse,
    )


class Profiles(unittest.TestCase):
    def setUp(self):
        self.c = c = view()
        origin = c.origin
        rng = np.random.default_rng(108)
        raw = rng.normal(size=(700, 3))
        pts = origin + [27.0, 42.0, 34.0] * raw / np.linalg.norm(
            raw, axis=1, keepdims=True
        )
        tri = ConvexHull(pts).simplices
        idx = np.flatnonzero((pts[:, 0] > 3) & (pts[:, 1] > 1520))[:9]
        self.tag = np.c_[idx, np.r_[np.arange(5, 11), 61, 291, 0], np.ones(9)]
        target = shifted(c, origin, np.array([3.0, -4.0, 0.0, 0.0, 0.0, 0.0]))
        self.fg = raster(target.project(pts), tri, *c.size)[0] >= 0
        self.xy = np.zeros((300, 2))
        self.xy[self.tag[:, 1].astype(int)] = target.project(pts[idx])[:, :2]
        self.args = (c, self.tag, pts, tri, self.fg, self.xy, origin, 0.5, 1480.0)

    def test_pivot_and_camera_derivative(self):
        p = self.c.origin + [10.0, 27.0, -12.0]
        for k in (0.0, 0.001):
            c = view(inverse=k)
            x = np.array([0.5, -1.0, 18.0, 2.0, -3.0, -5.0])
            lens = shifted(c, p, x)
            np.testing.assert_allclose(
                lens.project(p)[:2], c.project(p)[:2] + x[:2] * c.focal, atol=1.0e-7
            )
            np.testing.assert_allclose(lens.back(lens.project(p)), p, atol=1.0e-7)
            self.assertAlmostEqual(yaw(c), 76.0)
            self.assertLess(yaw(lens), 61.0)

    def test_mouth_cannot_move_camera(self):
        rig = UpperFace(*self.args)
        x = rig.fit(np.zeros(6))
        self.assertAlmostEqual(x[2], 0.0)
        np.testing.assert_allclose(x[:2], [3.0, -4.0], atol=0.25)
        self.assertLess(rig.stats(x)["outline_rms"], 0.4)
        self.xy[[0, 61, 291]] = 1.0e5
        copy = UpperFace(*self.args)
        np.testing.assert_allclose(copy.fit(np.zeros(6)), x, atol=1.0e-5)

    def test_invalid_inputs(self):
        a = list(self.args)
        rig = UpperFace(*a)
        self.assertRaises(ValueError, rig.fit, np.ones(6) * 50.0)
        a[4] = np.ones_like(self.fg)
        self.assertRaises(ValueError, UpperFace, *a)
        a = list(self.args)
        a[1][1, 0] = -1
        self.assertRaises(ValueError, UpperFace, *a)

    def test_ear_failure_is_not_perfect_alignment(self):
        stats = UpperFace(*self.args).stats(np.zeros(6))
        stats.update(
            upper={"angle": 8.0},
            orbit={"angle": 6.0},
            ear={"shift": [0.0, 0.0], "corr": 0.0},
        )
        unreliable = objective(stats)
        stats["ear"]["corr"] = 0.75
        self.assertGreater(unreliable, objective(stats))


if __name__ == "__main__":
    unittest.main()
