"""Known sensor errors, isolated from the geometry being assessed."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.oral_checks import (
    challenge,
    profile_traces,
    compare_rows,
    log_source,
    log_profile,
)
from inspection.records import Record


class OralChecks(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:120, :208]
        self.opening = (x > 50) & (x < 149) & (y > 22) & (y < 98)
        self.tooth = (x > 64) & (x < 87) & (y > 68) & (y < 86)
        self.image = np.zeros(x.shape + (3,), np.uint8)
        self.image[:] = [200, 116, 111]
        self.image[self.opening] = [73, 37, 35]
        self.image[self.tooth] = [212, 192, 157]
        self.blank = np.zeros_like(self.tooth)
        self.book = Record("test", "m", "f", "demo", "mouth", "v1")
        self.case = self.book.case("vowel", "profile", {})

    def test_patch_without_label_is_flagged(self):
        m = challenge(self.image, 0.2, self.opening, self.blank)
        self.assertEqual(m.status, "failed")
        self.assertGreater(m.stats["missed_mm2"], 8)
        log_source(self.book, self.case, m)
        self.assertEqual(
            self.book.rows["vowel/profile/enamel/source_conflict"]["status"], "failed"
        )

    def test_patch_not_a_label(self):
        a = challenge(self.image, 0.2, self.opening, self.tooth)
        b = challenge(self.image, 0.2, self.opening, self.blank)
        np.testing.assert_array_equal(a.evidence, b.evidence)
        self.assertFalse(a.missed.any())
        self.assertEqual(a.status, "inspect")
        self.assertEqual(
            challenge(self.image, 0.2, self.blank, self.tooth).status, "insufficient"
        )
        self.image[self.tooth] = [241, 241, 241]
        self.assertEqual(
            challenge(self.image, 0.2, self.opening, self.blank).status, "insufficient"
        )
        with self.assertRaises(ValueError):
            challenge(self.image, -1.0, self.opening, self.tooth)

    def test_fit_and_travel_are_distinct(self):
        t = np.repeat(np.array([[120], [115], [134], [129]], float), 320, axis=1)
        cov, rows = compare_rows(t, 0.2)
        self.assertEqual(cov, 1.0)
        self.assertAlmostEqual(rows["rest_offset"]["rms"], 2.8)
        self.assertAlmostEqual(rows["excursion"]["rms"], 0.0)
        t[-1] += 10
        log_profile(self.book, self.case, t, 100, 0.2, 0.4)
        self.assertEqual(
            self.book.rows["vowel/profile/outline.middle/excursion"]["error"], 2.0
        )
        t[:, :220] = np.nan
        self.assertEqual(compare_rows(t, 0.2)[1], {})

    def test_profiles_agree_on_forward_direction(self):
        def stroke(x):
            p = self.image.copy()
            p[:, x:] = [170, 172, 174]
            m = self.blank.copy()
            m[:, :x] = True
            return p, m

        a, base = stroke(130)
        b, action = stroke(147)
        f = lambda s: profile_traces(*(z[:, ::s] for z in (a, b, base, action)), s)
        np.testing.assert_allclose(f(1), f(-1), atol=0.01)
        self.assertLess(compare_rows(f(1), 0.2)[1]["excursion"]["rms"], 0.1)
        with self.assertRaises(ValueError):
            profile_traces(a, b, base, action, 0)
