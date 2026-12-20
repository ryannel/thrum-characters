"""Directional stereo corrections on known camera rays."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.section import Portrait
from depth.tangent_fit import refine, _ray_pixels
from depth.lenses import sample_grid
from depth.reconcile import reconcile
from depth.occluding_edges import continue_slope
from tests.test_depth_reconcile import fixture


class TangentTests(unittest.TestCase):
    def test_linearized_correspondence_uses_true_projection(self):
        p = fixture()
        c = p.c
        for k in (0.0, 0.008):
            p.f = Portrait(np.eye(3), 2.0, [62.0, 30.0, 2.0], [60.0, 28.0], k)
            y, x, uv, vel = sample_grid(p, p.z, stride=3, mask=p.bgrid)
            sense = _ray_pixels(p.f, uv, vel)
            for d in (-8.0, 0.0, 5.0):
                moved = c.unproject(np.c_[x, y, p.z[y, x].astype(float) + d])
                np.testing.assert_allclose(
                    sense(np.full(len(y), d)), p.f.project(moved)[:, :2], atol=3.0e-5
                )

    def test_plane_and_uniform_rescaling(self):
        solutions = []
        for size in (0.25, 1.0, 4.0):
            p = fixture(size)
            initial = p.q.copy()
            z = refine(p, p.z)
            np.testing.assert_allclose(z, p.z, atol=1.0e-5 * size)
            y, x = np.indices(z.shape)
            fault = p.z + np.float32(
                size * 3.0 * np.exp(-0.5 * ((x - 28.0) ** 2 + (y - 28.0) ** 2) / 20.0)
            )
            start = reconcile(p, fault)
            fixed = refine(p, start)
            self.assertLess(float(np.mean(abs(fixed - p.z))), float(np.mean(abs(start - p.z))))
            np.testing.assert_array_equal(initial, p.q)
            self.assertLess(float(np.max(abs(fixed - p.z))), 1.0 * size)
            solutions.append(fixed / size)
        for s in solutions[1:]:
            np.testing.assert_allclose(solutions[0], s, atol=1.0e-4)

    def test_continue_slope_at_a_grazing_silhouette_only(self):
        cam = Portrait(np.eye(3), 10.0, [50.0, 50.0, 0.0], [48.0, 50.0], 0.0)
        second = Portrait(
            Rotation.from_euler("x", 5.0, degrees=True).as_matrix(),
            10.0,
            [50.0, 50.0, 0.0],
            [50.0, 50.0],
            0.0,
        )
        y, x = np.indices((101, 101))
        valid = (y >= 17) & (y < 94) & (x > 16) & (x < 90)
        z = np.float32((y - 17) * 0.40)
        n = np.zeros(z.shape + (3,), dtype="f")
        n[:] = np.array([0.0, 4.0, 1.0]) / np.sqrt(17.0)
        good = continue_slope(cam, z, n, valid, 40.0, second, np.ones_like(valid))
        np.testing.assert_allclose(good, z, atol=1.0e-4)
        rolled = z.copy()
        rolled[17:19] += np.float32([0.9, 0.15])[:, None]
        before = rolled.copy()
        out = continue_slope(cam, rolled, n, valid, 40.0, second, np.ones_like(valid))
        self.assertGreater(float(np.min(out[18, 26:80] - out[17, 26:80])), 0.0)
        np.testing.assert_array_equal(out[~valid], rolled[~valid])
        np.testing.assert_array_equal(before, rolled)
        hold = continue_slope(cam, rolled, n, valid, 40.0, second, np.zeros_like(valid))
        np.testing.assert_array_equal(hold, rolled)


if __name__ == "__main__":
    unittest.main()
