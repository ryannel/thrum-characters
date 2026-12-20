"""Calibrated range reconciliation must not reward a shading-only improvement."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.camera import Camera
from depth.rays import View
from depth.merge import SensorPair
from depth.reconcile import choose, reconcile, range_normals
from depth.section import Portrait


def fixture(unit=1.0):
    y, x = np.indices((61, 129))
    a = Camera(np.eye(3), 2.0 / unit, [64.0, 30.0, 0.0])
    b = Camera(
        Rotation.from_euler("y", -33.0, degrees=True).as_matrix(), 2.0 / unit, [36.0, 30.0, 0.0]
    )
    za = np.zeros(x.shape, "f")
    first = np.ones_like(za, bool)
    qa = np.float32(np.c_[x.ravel(), y.ravel(), za.ravel()])
    na = np.zeros((*x.shape, 3), "f")
    na[..., 2] = 1.0
    v, u = np.indices((61, 73))
    zb = np.float32(np.tan(np.deg2rad(33.0)) * (u - 36.0) / b.scale)
    second = np.ones_like(zb, bool)
    nb = np.broadcast_to(b.R[:, 2].astype("f"), (*u.shape, 3)).copy()
    f = View("start", a, za, first, na)
    c = View("next", b, zb, second, nb)
    return SensorPair(
        25.0 * unit,
        qa,
        np.empty((0, 3), "i"),
        np.empty_like(qa, "uint8"),
        f,
        c,
        first,
        second,
        na,
        nb,
        dict(raw=zb, z=zb, mask=second),
    )


class RangeTests(unittest.TestCase):
    def test_exact_plane_keeps_every_sample(self):
        for size in (0.5, 1.0, 2.0):
            p = fixture(size)
            same = reconcile(p, p.z)
            np.testing.assert_array_equal(same, p.z)

    def test_bad_relief_is_rejected_without_moving_first_grid(self):
        p = fixture()
        y, x = np.indices(p.z.shape)
        start = p.q.copy()
        bumped = p.z + np.float32(3.0 * np.exp(-0.5 * ((x - 28.0) ** 2 + (y - 28.0) ** 2) / 20.0))
        choose_true = choose(p, bumped, [p.z], 1)
        self.assertLess(float(np.max(abs(choose_true - p.z))), 0.15)
        self.assertLess(float(np.max(abs(reconcile(p, bumped) - p.z))), 1.0)
        np.testing.assert_array_equal(choose(p, p.z, [bumped], 1), p.z)
        np.testing.assert_array_equal(start, p.q)

    def test_normals_follow_perspective_not_parallel_gradients(self):
        cam = Portrait(np.eye(3), 2.0, [11.0, 14.0, 0.0], [8.0, 9.0], 0.009)
        # Intersect a tilted plane with the true perspective sightline.
        y, x = np.indices((21, 23))
        i = np.float32([0.4, -0.3, 1.0])
        i /= np.linalg.norm(i)
        xy = np.stack((x, y, np.zeros_like(x)), axis=2)
        origin = cam.unproject(xy)
        direction = cam.unproject(xy + [0, 0, 1]) - origin
        z = -(origin @ i) / (direction @ i)
        n = range_normals(cam, z, *np.nonzero((x > 0) & (y > 0) & (x < 22) & (y < 20)))
        np.testing.assert_allclose(n, np.broadcast_to(i, n.shape), atol=0.00001)


if __name__ == "__main__":
    unittest.main()
