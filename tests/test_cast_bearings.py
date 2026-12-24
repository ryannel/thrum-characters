"""Cross-camera uncertainty and motion at a photographic silhouette."""

from pathlib import Path
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.silhouette_motion import bone_frame, contour, excursion, studio_edge


class Profile(unittest.TestCase):
    def test_right_edge(self):
        value = np.array([[3, -1, 1, -3], [-1, -3, -2, -1], [1, -1, 1, 1]])
        np.testing.assert_allclose(contour(value), [2.25, np.nan, np.nan])

    def test_grey_backdrop(self):
        frame = np.full((90, 180, 3), 202, "u1")
        frame[:, :87] = (231, 153, 99)
        edge = studio_edge(frame, [50, 20, 169, 80])
        self.assertAlmostEqual(float(np.median(edge)), 87.0, delta=1.5)
        frame[:, 152:159] = 50
        with self.assertRaises(ValueError):
            studio_edge(frame, [50, 20, 169, 80])

    def test_relative_change(self):
        rows = np.linspace(80.0, 130.0, 60)
        m = excursion(rows, rows - 6, rows + 42, rows + 39, 0.25)
        self.assertEqual((m["still"], m["rms"], m["bias"]), (1.5, 0.75, 0.75))
        rows[:4] = np.nan
        with self.assertRaises(ValueError):
            excursion(rows, rows, rows, rows, 0.25)

    def test_still_skull(self):
        a = np.random.default_rng(16).integers(0, 256, (400, 490, 3), dtype="u1")
        a = cv2.GaussianBlur(a, (7, 7), 1.6)
        b = cv2.warpAffine(a, np.float32([[1, 0, 3], [0, 1, 2]]), (490, 400))
        b[250:, 280:] = 0
        m, info = bone_frame(a, b, [352, 155], [390, 201], 0.5)
        self.assertGreater(info["flow"], 20)
        np.testing.assert_allclose(m[:, 2], [-3, -2], atol=0.1)
        with self.assertRaises(ValueError):
            bone_frame(a * 0, b, [352, 155], [390, 201], 0.5)
