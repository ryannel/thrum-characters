"""Camera-only calibration on known non-coplanar samples."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.bearing_fit import calibrate, measure, moved


class Bearings(unittest.TestCase):
    def setUp(self):
        def cam(k):
            return Lens(
                np.array([2048, 2560]),
                Rotation.from_euler("yx", [0.6 * k, -0.08 * k]).as_matrix(),
                np.array([3.0, 5.0, -12.0]),
                5.8 + k,
                np.array([1021.0 - 260 * k, 870.0]),
                0.0007,
            )

        self.true = {"front": cam(0), "turn": cam(1), "left": cam(-1)}
        xyz = np.random.default_rng(625).uniform(
            [-75, -100, -48], [75, 100, 60], (500, 3)
        )
        self.obs = {k: c.project(xyz)[:, :2] for k, c in self.true.items()}

    def test_known_camera_and_heldout(self):
        bad = dict(self.true)
        bad["turn"] = moved(bad["turn"], np.array([1.0, -2.0, 3.0, 15.0, -20.0, 1.4]))
        pairs = [("front", "turn"), ("left", "front"), ("turn", "left")]
        e = {pair: tuple(self.obs[k][:300] for k in pair) for pair in pairs}
        better, params = calibrate(bad, e, prior=0.1)
        self.assertIs(better["front"], bad["front"])
        for a, b in pairs:
            pts = [self.obs[k][300:] for k in (a, b)]
            d = measure(better[a], better[b], *pts)
            self.assertLess(float(np.median(abs(d))), 0.1)
            self.assertLess(float(np.quantile(abs(d), 0.99)), 0.5)

    def test_no_guessing_a_missing_baseline(self):
        p, q = self.obs["front"], self.obs["turn"]
        with self.assertRaisesRegex(ValueError, "Disconnected"):
            calibrate(self.true, {("front", "turn"): (p, q)})
        with self.assertRaises(ValueError):
            calibrate(self.true, {("front", "turn"): (p, q[:-1])})
        with self.assertRaises(ValueError):
            calibrate(self.true, {("front", "front"): (p, p)})
        with self.assertRaises(ValueError):
            calibrate(self.true, {}, fixed="unknown")
