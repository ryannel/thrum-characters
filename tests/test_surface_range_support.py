"""Cross-camera depth ordering must allow occlusion without assuming a match."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.camera import Camera
from depth.section import Sensor
from range_support import envelope, allowed, segment


class TestRangeSupport(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.eye(3), 1.0, [4.0, 4.0, 0.0])
        self.side = Camera(
            Rotation.from_euler("y", 90, degrees=True).as_matrix(), 1.0, [4.0, 4.0, 0.0]
        )
        self.m = np.ones((9, 9), bool)
        self.z = np.zeros((9, 9))

    def test_occlusion_and_boundary_touch(self):
        top = envelope(self.m, self.m, self.z, 1.0)
        ray = segment(
            self.camera, np.array([[4.0, 4.0]] * 3), np.array([-2.0, 2.0, 2.001]), 1.0
        )
        np.testing.assert_array_equal(
            allowed(self.camera, top, ray).any(axis=1), [True, True, False]
        )

    def test_two_individually_possible_but_jointly_impossible(self):
        ray = segment(self.camera, np.array([[4.0, 4.0]]), np.array([0]), 3.0)
        a = allowed(
            self.side, envelope(self.m & (np.arange(9) > 4), self.m, self.z, 0.01), ray
        )
        b = allowed(
            self.side, envelope(self.m & (np.arange(9) < 4), self.m, self.z, 0.01), ray
        )
        self.assertTrue(a.any() and b.any())
        self.assertFalse((a & b).any())
        self.assertTrue(
            allowed(
                self.side,
                envelope(self.m & (np.arange(9) > 4), self.m, self.z, 0.01, pad=1),
                ray,
            )[0, 32]
        )

    def test_invalid_is_unknown_and_background_blocks(self):
        ray = segment(self.camera, np.array([[4.0, 4.0]]), np.array([0]), 1.0)
        self.assertTrue(
            allowed(self.camera, envelope(self.m, ~self.m, self.z, 0.0), ray).all()
        )
        self.assertFalse(
            allowed(self.camera, envelope(~self.m, ~self.m, self.z, 0.0), ray).any()
        )
        ray = segment(self.camera, np.array([[9.0, 4.0]]), np.array([0]), 1.0)
        self.assertTrue(
            allowed(self.camera, envelope(~self.m, ~self.m, self.z, 0.0), ray).all()
        )

    def test_projects_through_every_intermediate_pixel(self):
        # A coarser segmentation may retain a false positive, never discard a hit.
        cam = Sensor(self.side.R, 1.0, [4.0, 4.0, 0.0], [4.0, 4.0], 0.018, 0.92)
        ray = segment(self.camera, np.array([[4.0, 4.0]]), np.array([0.0]), 3.0, bins=1)
        small = self.m & (np.arange(9) == 4)
        self.assertTrue(allowed(cam, envelope(small, self.m, self.z, 0.1), ray).any())
        fine = segment(
            self.camera, np.array([[4.0, 4.0]]), np.array([0.0]), 3.0, bins=128
        )
        self.assertTrue(allowed(cam, envelope(small, self.m, self.z, 0.1), fine).any())

    def test_depth_free_witness_across_true_masks(self):
        from width_support import displacement
        from ray_support import cone

        xy = np.array([[4.0, 4.0]])
        z = np.array([0.0])
        split = self.m & (abs(np.arange(9) - 4) >= 2)
        center = self.m & (np.arange(9) == 4)
        left = (self.side, split, cone(self.side, split))
        middle = (self.side, center, cone(self.side, center))
        coarse, dist = displacement(self.camera, xy, z, [left], span=1.0)
        self.assertTrue(coarse[0])
        self.assertAlmostEqual(dist[0], 1.5)
        coarse, dist = displacement(self.camera, xy, z, [left, middle], span=1.0)
        self.assertTrue(coarse[0])
        self.assertTrue(np.isinf(dist[0]))
        coarse, dist = displacement(self.camera, xy, z, [middle], span=1.0)
        self.assertEqual(dist[0], 0.0)

    def test_attachment_outline_skips_empty_and_truncated_columns(self):
        from range_support import lower_edge

        m = np.zeros((9, 9), bool)
        m[2:8, 1:6] = True
        m[8, 1] = True
        m[6, 2] = False
        valid = m.copy()
        valid[6, 3] = False
        [(key, xy, d)] = list(lower_edge(self.camera, m, valid, self.z, 1.0, -1.0))
        self.assertEqual(key, "termination")
        np.testing.assert_array_equal(xy, [[4.0, 6.0], [5.0, 6.0]])
        np.testing.assert_array_equal(d, self.z[6, 4:6])
        self.assertFalse(list(lower_edge(self.camera, m, valid, self.z, 1.0, -3.0)))
        self.assertFalse(
            list(lower_edge(self.camera, ~self.m, valid, self.z, 1.0, 0.0))
        )

    def test_unknown_behind_sensor(self):
        c = Sensor(np.eye(3), 1.0, [4.0, 4.0, 0.0], [4.0, 4.0], 0.25, 1.0)
        ray = segment(self.camera, np.array([[4.0, 4.0]]), np.array([6.0]), 1.0)
        self.assertTrue(allowed(c, envelope(~self.m, self.m, self.z, 0.1), ray).all())


if __name__ == "__main__":
    unittest.main()
