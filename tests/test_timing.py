import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.timing import Segment, blend


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.rest = np.array([[0, 2, 1.0], [2, 3, 4], [1, 1, 1]])
        self.end = np.array([[0, 2, 2.0], [2, 3, 5], [1, 1, 1]])
        self.seg = Segment.from_targets(
            self.rest, self.end, ["lid", "lid", "mouth"], 0.02, [1, 3, 4]
        )
        self.curve = np.linspace(0.0, 1.0, 11)
        self.pts = np.array(
            [self.rest + c * (self.end - self.rest) for c in self.curve]
        )

    def check(self, pts):
        return self.seg.audit(self.curve, [self.seg.observe(x) for x in pts], 25)

    def test_delivery_missing_opposed_and_gain(self):
        self.assertEqual(self.check(self.pts)["lid"]["status"], "delivered")
        self.assertEqual(
            self.check(self.pts * 0 + self.rest)["lid"]["status"], "missing"
        )
        self.assertEqual(
            self.check(2 * self.rest - self.pts)["lid"]["status"], "opposed"
        )
        self.assertEqual(
            self.check((self.rest + self.pts) / 2)["lid"]["status"], "endpoint"
        )

    def test_late_with_correct_endpoint(self):
        late = np.sqrt(1.0 - (1.0 - self.curve) ** 2)
        pts = np.array(
            [self.rest + c * (self.end - self.rest) for c in 1.0 - late[::-1]]
        )
        cell = self.check(pts)["lid"]
        self.assertEqual(cell["status"], "timing")
        self.assertGreater(cell["lag_ms"], 100.0)

    def test_quiet_region_leak_and_off_path(self):
        p = self.pts.copy()
        p[4, :, 0] = p[4, :, 0] + 0.5
        a = self.check(p)
        self.assertEqual(a["lid"]["status"], "off_path")
        self.assertEqual(a["mouth"]["status"], "leak")
        self.assertEqual(a["lid"]["worst"], 4)
        self.assertEqual(self.check(self.pts)["mouth"]["status"], "below_floor")

    def test_area_weights(self):
        x = self.end.copy()
        x[0, 2] += 1.0
        gain, r = self.seg.observe(x)["lid"]
        self.assertAlmostEqual(gain, 1.25)
        self.assertAlmostEqual(r, np.sqrt(3.0) / 4.0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            self.seg.observe(self.pts[4, :1])
        with self.assertRaises(ValueError):
            self.seg.audit(self.curve, [], 24.0)
        with self.assertRaises(ValueError):
            self.seg.audit(self.curve[::-1], [{}] * 11, 24.0)
        with self.assertRaises(ValueError):
            Segment.from_targets(
                self.rest, self.end, ["L", "L", "R"], 0.1, [0.0, -1.0, 2.0]
            )
        with self.assertRaises(ValueError):
            blend({}, {}, 1.1)
        self.assertEqual(blend({"x": 1.0}, {"y": 0.8}, 0.25), {"x": 0.75, "y": 0.2})
