"""Known apertures with glints and a stable but incorrect lid edge."""

from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.pupil_visibility import evidence, classify
from inspection.pupil_anchor import probe


class Visibility(unittest.TestCase):
    def setUp(self):
        self.c = np.full((184, 276, 3), 105, np.uint8)
        cv2.circle(self.c, (138, 91), 16, (9, 9, 9), -1)
        self.step = 0.101

    def crop(self):
        return cv2.GaussianBlur(self.c, (0, 0), 0.78)

    def test_reflection(self):
        for y in [88, 75]:
            self.setUp()
            cv2.circle(self.c, (138, y), 5, (228, 228, 228), -1)
            img = self.crop()
            p = probe(img, self.step)
            w = evidence(img, self.step, p)
            r = w.record
            self.assertEqual(r["status"], "consistent")
            np.testing.assert_allclose(r["registered"], [138.0, 91.0], atol=0.25)
            self.assertLess(
                abs(r["ellipse"]["area"] / (np.pi * (16 * self.step) ** 2) - 1.0), 0.05
            )
            self.assertGreater(w.disturbed.sum(), 64)
            self.assertLess(w.dark.sum(), 790)
            self.assertEqual(w.kept.shape[0] + w.refused.shape[0], 128)
            self.assertEqual(r["raw_area"], p["area"])
            self.assertGreater(r["challenges"], 0)

    def test_deceptive_lid(self):
        cv2.rectangle(self.c, (110, 96), (161, 120), (80, 80, 80), -1)
        img = self.crop()
        old = evidence(img, self.step, wide=False).record
        self.assertEqual(old["status"], "consistent")
        self.assertGreater(abs(old["registered"][1] - 91) * self.step, 0.4)
        new = evidence(img, self.step).record
        self.assertEqual(new["status"], "sector_sensitive")
        self.assertGreater(new["sector_shift"], 0.4)
        self.assertEqual(new["anchor"], old["anchor"])

    def test_unobservable_and_provenance(self):
        c = np.full_like(self.c, 80)
        r = evidence(c, self.step).record
        self.assertEqual(r["status"], "no_anchor")
        self.assertNotIn("registered", r)
        self.assertNotIn("ellipse", r)
        raw = probe(self.crop(), self.step)
        with self.assertRaises(ValueError):
            evidence(c, self.step, raw)
        self.assertEqual(classify(np.zeros((14, 2)), self.step)["status"], "short_arc")
        with self.assertRaises(ValueError):
            classify(np.full((21, 2), np.nan), self.step)

    def test_physical_coordinates(self):
        angles = np.arange(128) * 2 * np.pi / 128.0
        c = np.array([0.2, -0.4])
        points = np.c_[1.3 * np.cos(angles), 0.66 * np.sin(angles)] + c
        for step in [0.051, 0.133]:
            r = classify(points / step, step)
            self.assertEqual(r["status"], "consistent")
            np.testing.assert_allclose(r["ellipse"]["center"], c, atol=0.002)
            self.assertAlmostEqual(r["ellipse"]["area"], np.pi * 1.3 * 0.66, places=3)
            self.assertNotEqual(
                classify(points[:58] / step, step)["status"], "consistent"
            )
