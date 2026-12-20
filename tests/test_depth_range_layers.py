"""A flat patch ending at an occlusion must not extrude into a shelf on rotation."""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.camera import Camera
from depth.inspection import projected_spans, pair
from depth.range_layers import separate_samples, restore_unshared
from depth.relief import mesh
from depth.section import raster_camera


def setup(unit=1.0, drop=True):
    camera = Camera(np.eye(3), 5. / unit, [63., 47., 0.])
    y, x = np.indices((96, 128))
    mask = (x > 14) & (x < 112) & (y > 8) & (y < 87)
    z = ((x >= 64) * (12. * unit if drop else 0.)).astype("f")
    v, t = mesh(z, mask, camera)
    q = np.float32(camera.project(v))
    n = np.full(q.shape, [127, 127, 255], dtype=np.uint8)
    return camera, (q, t, n), mask


class DiscontinuityTest(unittest.TestCase):
    def test_correct_plate_is_an_identity(self):
        c, original, mask = setup(drop=False)
        self.assertIs(separate_samples(c, original), original)
        views = [("a", c, mask), ("b", c, mask)]
        self.assertIs(restore_unshared(c, original, original, views, 20.), original)

    def test_prior_visible_samples_hold(self):
        c, original, mask = setup()
        views = [("a", c, mask), ("b", c, mask)]
        self.assertIs(restore_unshared(c, original, original, views, 20.), original)

    def test_split_keeps_native_width_and_depth_across_scales(self):
        for unit in (.125, 1., 8.):
            c, original, mask = setup(unit)
            first = raster_camera(c, *original[:2], 128, 96)
            new = separate_samples(c, original)
            hit, _, d = raster_camera(c, *new[:2], 128, 96)
            self.assertGreater(len(new[0]), len(original[0]))
            np.testing.assert_array_equal(first[2], d)
            # At a shared vertex the visible face can change from the
            # interpolating wall to its neighbour at identical depth.
            np.testing.assert_array_equal(first[0] >= 0, hit >= 0)
            np.testing.assert_array_equal(new[2][new[1]], original[2][original[1]])
            np.testing.assert_array_equal(new[0][new[1], :2], original[0][original[1], :2])
            self.assertLess(float(np.ptp(new[0][new[1], 2], axis=1).max() * c.scale), 3.)
            yaw = Rotation.from_euler("y", 35, degrees=True).as_matrix()
            oblique = Camera(yaw, c.scale, c.offset)
            def extent(m):
                p = oblique.project(c.unproject(m[0]))
                ids, _, _ = raster_camera(oblique, p, m[1], 128, 96)
                return projected_spans(p, m[1], ids)
            self.assertGreater(extent(original).max(), 20.)
            self.assertLess(extent(new).max(), 3.)

    def test_review_uses_the_mismatch_and_projected_face_together(self):
        domain = np.ones((70, 80), bool)
        source = np.full((*domain.shape, 3), [0., 0., 1.], "f")
        bad = source.copy()
        bad[15:60, 25:30] = [1., 0., 0.]
        width = np.ones(domain.shape, "f")
        width[25:55, 20:40] = 18.
        z = np.zeros_like(width)
        data = pair(z, z, source, source, bad, domain, domain, domain,
                    domain, 50., extent=width, full=False)
        self.assertEqual(data["stretch"]["regions"]["pixels"], 150)
        for x, y in data["focus"]["stretch"][0]["markers"]:
            self.assertTrue(25 <= x < 30 and 25 <= y < 55)
        self.assertEqual(data["covered"], domain.size)

