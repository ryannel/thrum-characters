"""Visible edge pairs, missing rays, rigid articulation and uncertainty."""

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.incisor_gap import sample
from inspection.visibility import Evidence
from harness.tooth_window import estimate
from harness.articulation_guess import JawSamples
from harness.stage import Lens
from inspection.plane import Plane
from raster import raster


class Gaps(unittest.TestCase):
    def setUp(self):
        self.h = np.zeros((100, 100), bool)
        self.l = self.h.copy()
        self.h[10:32, 10:89] = True
        self.l[40:69, 20:88] = True
        self.origin = np.array([50, 30])

    def test_paired(self):
        h, l = self.h, self.l
        h[38, 23:88] = True  # One-pixel gleam
        l[37, 38:76] = True
        q = sample(h, l, self.origin, 0.2)
        self.assertAlmostEqual(q.report()["gap"], 1.6)
        self.assertAlmostEqual(q.width, 68 * 0.2)
        t = sample(h, np.roll(l, -8, axis=0), self.origin, 0.2)
        self.assertAlmostEqual(t.report()["gap"], 0.0)
        self.assertAlmostEqual(t.compare(q)["gap"]["bias"], -1.6)
        self.assertAlmostEqual(t.compare(q)["lower"]["mae"], 1.6)
        self.assertAlmostEqual(t.compare(q)["upper"]["mae"], 0.0)

    def test_lost(self):
        h, l = self.h, self.l
        q = sample(h, l, self.origin, 0.2)
        t = sample(h, l & False, self.origin, 0.2)
        z = t.compare(q)
        self.assertEqual(t.width, 0.0)
        self.assertNotIn("gap", z)
        self.assertAlmostEqual(z["lost_mm"], q.width)
        self.assertNotIn("gap", sample(l, h, self.origin, 0.2).report())
        self.assertRaises(ValueError, q.compare, sample(h, l, self.origin, 0.3))
        self.assertRaises(ValueError, sample, h, l[:-1], self.origin, 0.2)
        self.assertRaises(ValueError, sample, h, l, self.origin, np.nan)
        self.assertRaises(ValueError, sample, h, l, self.origin, 0.0)
        self.assertRaises(ValueError, sample, h, l, [200, 10], 0.2)

    def test_driven(self):
        c = Lens(
            np.array([120, 120]),
            np.eye(3),
            np.zeros(3),
            5.0,
            np.array([59.5, 59.5]),
            0.0,
        )
        shot = SimpleNamespace(
            split="fit",
            action="aa",
            bearing="front",
            profile=0,
            camera=c,
            plane=Plane(c.center, 0.2, (120, 120), 0.2),
            anchor=c.center,
        )

        # Uniform rectangular upper and lower teeth. A biased lower area
        # measurement on purpose. The true separation is 5 mm.
        def base(a, b):
            return np.array([[-8, a, 0], [8, a, 0], [8, b, 0], [-8, b, 0]], float)

        tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
        top = np.array([True, True, False, False])
        steps = np.linspace(0, 1, 9)
        points = np.array(
            [np.vstack((base(0.0, 4.0), base(-8 * u - 3, -8 * u))) for u in steps]
        )
        samples = JawSamples(steps, points, tri, ~top)
        hit, _, _ = raster(c.project(points[5]), tri, 120, 120)

        def mask(a):
            return Evidence(a, a, a, 1.0)

        g = dict(
            opening=mask(np.ones_like(hit, bool)),
            upper_teeth=mask((hit >= 0) & top[hit]),
            lower_teeth=mask((hit >= 0) & ~top[hit]),
        )
        area = dict(
            steps=steps.tolist(),
            jaw=0.0,
            views={
                "front": dict(
                    confidence=1.0, curve=np.linspace(0.78, 0.76, len(steps)).tolist()
                )
            },
        )
        r = estimate([(shot, g)], samples, top, area)
        self.assertEqual(r["jaw"], steps[5])
        self.assertAlmostEqual(r["views"]["front"]["observed"]["gap"], 5.0)
        g["lower_teeth"].split_dice = 0.20
        self.assertEqual(
            estimate([(shot, g)], samples, top, area)["source"], "arch_only"
        )
        self.assertRaises(
            ValueError, estimate, [(shot, g), (shot, g)], samples, top, area
        )
        shot.split = "reserved"
        self.assertRaises(ValueError, estimate, [(shot, g)], samples, top, area)


if __name__ == "__main__":
    unittest.main()
