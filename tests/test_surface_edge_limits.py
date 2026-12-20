"""An operation may lose supported width even while the mean range improves."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from edge_limits import crossing, common_change, recover
from tests.test_surface_rim_transport import scene
from depth.section import raster_camera


class TestLimits(unittest.TestCase):
    def test_signed_intersection(self):
        target = np.array([-4, -4, -1, 0, 1, 3, 7, 5, -4])
        prior = np.array([1, -3, -5, 2, -4, 2, 9, 0, -1])
        np.testing.assert_array_equal(
            common_change(target, prior), [0, -3, -1, 0, 0, 2, 7, 0, -1]
        )

    def test_ambiguous_measurements(self):
        points = np.array(
            [[1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], bool
        )
        known = np.ones_like(points)
        known[1, 2] = False
        end = crossing(np.arange(-1, 3), points, known)
        self.assertEqual(end[0], 1)
        self.assertTrue(np.all(np.isnan(end[1:])))

    def test_disagreeing_prior(self):
        for dx in [-3.0, 0.0, 3.0]:
            v, t, n, e = scene(3.0)
            old = v.copy()
            old[:n, 0] += dx
            shift, _ = recover(v, t, [e], 30.0, old=(old, t))
            if dx == 3:
                self.assertGreater(np.median(shift[:n, 0]), 0.0)
            else:
                np.testing.assert_array_equal(shift, 0.0)
            np.testing.assert_array_equal(shift[n:], 0.0)

    def test_correct_after_remesh(self):
        v, t, n, e = scene(0.0)
        old = v.copy()
        old[:n, 1] += 3.0
        dx, _ = recover(v, t, [e], 30.0, old=(old, t))
        np.testing.assert_array_equal(dx, 0.0)

    def test_recovers_lost_layer_without_dragging_background(self):
        for span in (0.03, 1.0, 62.5):
            scale = span / 30.0
            v, t, n, e = scene(2.0, scale=scale)
            old = v.copy()
            old[:n, 0] += 2.0 * scale

            def wrong():
                f, b, d = raster_camera(
                    e.camera,
                    np.float32(e.camera.project(v)),
                    t,
                    161,
                    161,
                    exterior_only=True,
                )
                return int(((d > scale * 5) != (e.z > scale * 5)).sum())

            before = wrong()
            for _ in range(6):
                move, _ = recover(v, t, [e], span, old=(old, t))
                v += move
            self.assertEqual(before, 480)
            self.assertEqual(wrong(), 0)
            np.testing.assert_array_equal(v[n:], old[n:])
            np.testing.assert_array_equal(v[:n, 2], old[:n, 2])


if __name__ == "__main__":
    unittest.main()
