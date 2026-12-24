"""An inconsistent correspondence has a measurable floor independent of a fitter."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.ray_consistency import Bundle, Track


def lens(angle, inverse=0.001):
    R = Rotation.from_euler("y", angle, degrees=True).as_matrix()
    return Lens(
        np.array([400, 400]),
        R,
        np.array([0.0, 1530.0, -23.0]),
        5.0,
        np.array([199.5, 199.5]),
        inverse,
    )


class ConeTests(unittest.TestCase):
    def setUp(self):
        self.p = np.array([21.0, 1527.0, 12.0])
        self.start = self.p + [1.0, 2.0, -3.0]

    def point(self, cam, offset=(0.0, 0.0)):
        return Track(cam, cam.project(self.p)[:2] + offset, 0.2)

    def test_perspective_rectangles(self):
        v = self.point(lens(-62.0))
        rng = np.random.default_rng(42)
        delta = rng.normal(size=(120, 3)) * 2.0
        for r in [0.1, 1.0, 2.0, 3.0]:
            A, b = v.halfspaces(r)
            p = delta + self.p
            in_world = (p @ A.T <= b).all(1)
            in_image = [np.all(abs(v.error(x)) <= r) for x in p]
            np.testing.assert_array_equal(in_world, in_image)

    def test_consistent(self):
        tracks = {str(i): self.point(lens(i)) for i in [0, -57, 72]}
        study = Bundle(tracks, self.start).diagnose()
        np.testing.assert_allclose(study["rms_fit"], self.p, atol=0.00001)
        self.assertLess(study["interval"][1], 1.0e-6)
        for v in study["views"].values():
            np.testing.assert_allclose(
                v["without"]["predicted_error"], 0.0, atol=0.00001
            )

    def test_impossible_correspondence(self):
        # Orthographic yaw keeps vertical coordinates common. Two
        # observations agree on y. The third is 6 mm higher.
        tracks = {
            str(i): self.point(lens(i, 0.0), [0.0, -30.0 if i == 60 else 0.0])
            for i in [0, -62, 60]
        }
        packet = Bundle(tracks, self.start)
        self.assertIsNone(packet.feasible(2.99))
        self.assertIsNotNone(packet.feasible(3.01))
        result = packet.diagnose()
        lower, upper = result["interval"]
        self.assertAlmostEqual(lower, 3.0, delta=0.0011)
        self.assertLessEqual(lower, 3.0 + 1.0e-8)
        self.assertGreaterEqual(upper, 3.0 - 1.0e-8)
        self.assertAlmostEqual(upper, 3.0, delta=0.0011)
        drop = result["views"]["60"]["without"]
        self.assertLess(drop["interval"][1], 1.0e-6)
        self.assertAlmostEqual(drop["predicted_error"][1], 6.0, places=4)

    def test_degenerate_or_invalid(self):
        c = lens(12.0)
        ray = self.point(c)
        self.assertRaises(ValueError, Track, c, np.zeros(3), 0.2)
        self.assertRaises(ValueError, Track, c, np.zeros(2), np.nan)
        self.assertRaises(ValueError, Bundle, {"front": ray}, self.start)
        tracks = {"a": ray, "b": ray, "c": ray}
        self.assertRaises(ValueError, Bundle, tracks, self.start, radius=10000)
        study = Bundle(tracks, self.start).diagnose()
        self.assertLess(study["singular"][-1], 1.0e-8)
        self.assertNotIn("predicted_error", study["views"]["c"]["without"])
