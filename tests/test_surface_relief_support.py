"""When an observed fold is present, preserve it. Remove an unsupported copy."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "proof/80-surface")]
from tests.test_surface_finish import barrel, plate
from relief_support import correct


def relief():
    v, t = barrel(96, 41)
    x, y, z = v.T
    ridge = np.exp(-((x / 0.045) ** 2 + ((y + 0.22) / 0.17) ** 2)) * (z > 0)
    w = v.copy()
    w[:, 2] += 0.088 * ridge
    return v, w, t


def views(v, t, scale):
    return [plate(str(a), scale, a, v * scale, t) for a in (0, -45, 45, 90, -90)]


class TestReliefSupport(unittest.TestCase):
    def test_exact_input_stays_exact_at_every_working_scale(self):
        v, w, t = relief()
        for surface in (v, w):
            images = views(surface, t, 1.0)
            for pitch in (0.007, 0.016):
                delta, report = correct(surface, t, images, 1.0, pitch=pitch)
                np.testing.assert_array_equal(delta, 0)
                self.assertEqual(report["affected"], 0)

    def test_flat_evidence_rejects_a_spurious_ridge_across_units(self):
        v, w, t = relief()
        for unit in (0.02, 1.0, 120.0):
            delta, report = correct(w * unit, t, views(v, t, unit), unit)
            self.assertGreater(report["affected"], 0)
            initial = np.linalg.norm(w - v)
            self.assertLess(np.linalg.norm(w + delta / unit - v), 0.75 * initial)

    def test_a_real_nearby_fold_survives(self):
        v, w, t = relief()
        # Copy a ridge around the cylinder. Keep the true ridge unchanged.
        duplicate = w.copy()
        p = np.roll((w - v)[:-1, 2].reshape(-1, 96), 10, axis=1).ravel()
        duplicate[:-1, 0] += 0.61 * p
        duplicate[:-1, 2] += 0.79 * p
        shift, _ = correct(duplicate, t, views(w, t, 1.0), 1.0)
        self.assertLess(
            np.linalg.norm(shift[w[:, 2] - v[:, 2] > 0.04], axis=1).max(), 0.001
        )
        self.assertLess(
            np.linalg.norm(duplicate + shift - w), 0.8 * np.linalg.norm(duplicate - w)
        )

    def test_no_invented_support_when_depth_is_missing(self):
        v, w, t = relief()
        images = [replace(e, valid=np.zeros_like(e.domain)) for e in views(v, t, 1.0)]
        moved, report = correct(w, t, images, 1.0)
        np.testing.assert_array_equal(moved, 0)
        self.assertFalse(any(report["votes"].values()))

    def test_range_alone_cannot_flatten_a_confirmed_bend(self):
        v, w, t = relief()
        smooth = views(v, t, 1.0)
        mixed = [
            replace(e, z=f.z, valid=e.valid & f.valid)
            for e, f in zip(views(w, t, 1.0), smooth)
        ]
        moved, report = correct(w, t, mixed, 1.0)
        np.testing.assert_array_equal(moved, 0)
        self.assertEqual(report["affected"], 0)

    def test_smoothing_away_a_duplicate_preserves_the_original(self):
        v, w, t = relief()
        duplicate = w.copy()
        p = np.roll((w - v)[:-1, 2].reshape(-1, 96), 10, axis=1).ravel()
        duplicate[:-1, 0] += 0.61 * p
        duplicate[:-1, 2] += 0.79 * p
        ridge = w[:, 2] - v[:, 2] > 0.04
        for unit in (0.02, 1.0, 120.0):
            with self.subTest(unit=unit):
                images = views(w, t, unit)
                x = duplicate.copy()
                for _, settings in [
                    [
                        "confirm",
                        {
                            "power": 3,
                            "noise": 0.055,
                            "guide": 0.16,
                            "resolve": {
                                "sweep": 0.169,
                                "soft": 0.036,
                                "baseline": 0.055,
                            },
                            "data_fraction": 0,
                            "limit": 0.145,
                            "gain": 1.04,
                        },
                    ],
                    [
                        "confirm",
                        {
                            "power": 3,
                            "noise": 0.043,
                            "guide": 0.11,
                            "resolve": {
                                "sweep": 0.104,
                                "soft": 0.035,
                                "baseline": 0.055,
                            },
                            "data_fraction": 0,
                            "limit": 0.097,
                            "gain": 0.9,
                        },
                    ],
                ]:
                    delta, _ = correct(x * unit, t, images, unit, **settings)
                    steady, _ = correct(w * unit, t, images, unit, **settings)
                    np.testing.assert_array_equal(steady, 0)
                    x += delta / unit
                self.assertLess(
                    np.linalg.norm(x - w), 0.5 * np.linalg.norm(duplicate - w)
                )
                np.testing.assert_array_equal(x[ridge], w[ridge])
