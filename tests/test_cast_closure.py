"""An expression and an autonomous blink occupy distinct channels."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / "pipeline"),
    str(root / "proof" / "98-sculpt"),
    str(root / "proof" / "100-cast"),
]
from harness.blink_mixture import adjustment, blink_fraction, roll_fit
from rehearsal import weights, combine, direction


class Coordination(unittest.TestCase):
    def test_fraction(self):
        for partial in (0.0, 0.1, 0.37, 0.81):
            for f in (0.0, 0.4, 1.0):
                total = partial + f * (1 - partial)
                self.assertAlmostEqual(blink_fraction(total, partial), f)
        self.assertEqual(blink_fraction(0.1, 0.4), 0)
        with self.assertRaises(ValueError):
            blink_fraction(0.1, 1.0)

    def test_arc(self):
        rng = np.random.default_rng(16)
        centre = np.array([-35.0, 1520.0, 65.0])
        radius = np.array([13.5, 12.0, 12.6])
        points = rng.normal(size=(280, 3))
        points = points / np.linalg.norm(points, axis=1)[:, None]
        v = centre + radius * points
        angle = np.array([-0.021, 0.011, 0.002])
        d = (Rotation.from_rotvec(angle).apply(points) - points) * radius
        result = roll_fit(v, d, centre, radius)
        np.testing.assert_allclose(result, angle, atol=1.0e-10)
        rim = np.arange(144).reshape(12, 12)
        lining = np.vstack((rim[:1], np.arange(144, 240).reshape(8, 12)))
        blink = rng.uniform(-0.28, 0.28, size=v.shape)
        extra, arc = adjustment(v, blink, d, rim, lining, centre, radius)
        self.assertTrue(np.all(extra[240:] == 0))
        result = (v + blink + d + extra - centre) / radius
        expected = Rotation.from_rotvec(arc).apply((v + blink - centre) / radius)
        for indices in (rim[:5], lining[:4]):
            np.testing.assert_allclose(result[indices], expected[indices], atol=1.0e-10)
        with self.assertRaises(ValueError):
            adjustment(v, blink, d, rim, lining + 1, centre, radius)

    def test_tracks(self):
        self.assertEqual(direction(1), direction(145))
        self.assertEqual(weights(1), weights(145))
        actions = {
            k: dict(controls={"eyeBlinkLeft": 0.23, "jawOpen": 0.81})
            for k in ("aa", "oo", "smile", "sad")
        }
        for frame in range(1, 146):
            blend = weights(frame)
            controls = combine(actions, blend)
            self.assertAlmostEqual(
                blink_fraction(
                    controls["eyeBlinkLeft"], 0.23 * sum(blend[k] for k in actions)
                ),
                blend["blink"],
            )
            self.assertTrue(0 <= controls["jawOpen"] <= 1)
        self.assertEqual(combine(actions, weights(132))["eyeBlinkRight"], 1.0)
        self.assertEqual(combine(actions, weights(85))["jawOpen"], 0.0)
        with self.assertRaises(ValueError):
            weights(200)
