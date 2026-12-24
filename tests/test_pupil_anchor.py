"""Visible dark-core controls under occlusion, threshold and intensity changes."""

from pathlib import Path
import sys
import unittest
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.pupil_anchor import probe, compare


class Aperture(unittest.TestCase):
    def setUp(self):
        im = np.full((160, 240, 3), 168, np.uint8)
        cv2.ellipse(im, (136, 82), (17, 28), 12, 0, 360, (91, 85, 72), -1)
        cv2.ellipse(im, (136, 82), (6, 11), 5, 0, 360, (7, 8, 7), -1)
        cv2.circle(im, (139, 77), 2, (250, 250, 250), -1)
        self.image = im
        self.step = 0.11

    def test_detect(self):
        for k in (self.image, self.image // 2):
            r = probe(k, self.step)
            self.assertEqual(r["status"], "supported")
            self.assertLess(np.linalg.norm(np.array(r["xy"]) - [136, 82]), 1.0)
        r = probe(self.image[:, ::-1].copy(), self.step)
        self.assertAlmostEqual(
            r["xy"][0] + probe(self.image, self.step)["xy"][0], 239.0
        )

    def test_occluded_and_ambiguous(self):
        a = np.full_like(self.image, 120)
        cv2.line(a, (20, 80), (199, 80), (0, 0, 0), 3)
        self.assertEqual(probe(a, self.step)["status"], "insufficient")
        b = self.image.copy()
        cv2.circle(b, (107, 58), 9, (0, 0, 0), -1)
        self.assertEqual(probe(b, self.step)["status"], "competing")

    def test_missing_is_not_zero(self):
        r = probe(self.image, self.step)
        p = np.zeros(self.image.shape[:2], dtype="B")
        v = np.ones_like(p, dtype=bool)
        d = compare(r, p, v, self.step)
        self.assertEqual(d["status"], "hidden")
        self.assertIsNone(d["to_eye"])
        self.assertNotIn("error", d)
        cv2.circle(p, (142, 80), 7, 4, -1)
        d = compare(r, p, v, self.step)
        self.assertEqual(d["status"], "visible")
        self.assertAlmostEqual(
            d["error"], np.linalg.norm([142 - r["xy"][0], 80 - r["xy"][1]]) * self.step
        )
        with self.assertRaises(ValueError):
            compare(r, p, ~v, self.step)
