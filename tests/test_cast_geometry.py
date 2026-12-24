"""Registration, H3 role contracts and consistent full-body crop framing."""

from pathlib import Path
import unittest
import sys
import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/100-cast"))
from fields100 import windows
from frequency import matched, contrast
import turn100
from edit import h3


class TestCameras(unittest.TestCase):
    def test_scales(self):
        poses = np.random.default_rng(42).normal(0.5, 0.4, (63, 3))
        for size in [(3072, 4608), (5632, 8448), (2048, 3072)]:
            region = windows(size, poses)
            self.assertEqual(len(region), 10)
            self.assertTrue({"_kneeA", "_kneeB", "_knees"} <= region.keys())
            self.assertEqual(region["full"], [0, 0, *size])
            for tag, (x, y, r, b) in region.items():
                self.assertTrue(0 <= x < r <= size[0] and 0 <= y < b <= size[1])
                if tag != "full":
                    self.assertLessEqual(abs(4 * (r - x) - 3 * (b - y)), 6)
        with self.assertRaises(ValueError):
            windows((768, 1024), poses)
        with self.assertRaises(ValueError):
            windows((3072, 4608), poses[:-1])

    def test_registration(self):
        gray = np.random.default_rng(3).uniform(50, 200, (250, 220)).astype("f")
        a = contrast(gray)
        b = np.roll(a, (-4, 7), (0, 1))
        m = matched(a, b, 95, 125, 56)
        self.assertEqual(m["translation"], [7, -4])
        self.assertGreater(min(m["corr"]), 0.999)
        b[:, :, 0] = np.random.default_rng(8).normal(size=gray.shape)
        m = matched(a, b, 95, 125, 56)
        self.assertEqual(m["translation"], [7, -4])
        self.assertLess(abs(m["corr"][0]), 0.04)

    def test_role(self):
        with patch.object(turn100, "edit", side_effect=lambda name, *a: h3(*a)):
            g = turn100.stand("trial", "main", "close", "side")
            self.assertEqual(g["src3"]["inputs"]["image"], "side.png")
            for view in turn100.ANGLE:
                m = turn100.orbit("trial", view, "orig", "camera", role="guide")
                prompt = m["condition"]["inputs"]["prompt"]
                self.assertIn("opaque", prompt)
                self.assertIn("<Picture 2>", prompt)
            with self.assertRaises(ValueError):
                turn100.orbit("trial", "left", "a", "b")
