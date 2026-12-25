"""Known visible columns, uncertain material and support loss in a fixed frame."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import numpy as np
from inspection.arch_window import window


class ArchWindowTests(unittest.TestCase):
    def setUp(self):
        y = np.indices((35, 8))[0]
        self.top = (y >= 2) & (y < 11)
        self.bottom = (y >= 18) & (y < 24)
        self.visible = (y >= 2) & (y < 24)

    def case(self, hi=None, lo=None, possible=None):
        u, bottom = self.top, self.bottom
        return window(
            (u, u if hi is None else hi),
            (bottom, bottom if lo is None else lo),
            self.visible if possible is None else possible,
            3.5,
            0.2,
        )

    def test_exact_and_covered(self):
        ref = self.case()
        self.assertAlmostEqual(ref.width, 1.6)
        np.testing.assert_allclose(ref.gaps, 1.4)
        own = ref.check(self.top, self.bottom, self.visible)
        self.assertAlmostEqual(own["actual"]["rejected_mm"], 0.0)
        self.assertAlmostEqual(own["gap"]["mae"], 0.0)
        hidden = ref.check(self.top, self.bottom & False, self.visible)
        self.assertEqual(hidden["both_mm"], 0.0)
        self.assertIsNone(hidden["gap"])
        self.assertAlmostEqual(hidden["height"]["mae"], 1.2)
        self.assertEqual(hidden["possible"]["rejected_mm"], 0.0)

    def test_impossible_by_fixed_upper_even_with_arbitrary_lower(self):
        ref = self.case()
        long = self.top.copy()
        long[11:16, :6] = True
        report = ref.check(long, self.bottom, self.visible)
        self.assertAlmostEqual(report["possible"]["rejected_mm"], 1.2)
        self.assertAlmostEqual(report["gap"]["bias"], -1.0)
        self.assertAlmostEqual(report["possible"]["shortage"]["mae"], 0.75)
        relaxed = ref.check(long, self.bottom, self.visible, allowance=1.0)
        self.assertAlmostEqual(relaxed["possible"]["rejected_mm"], 0.0)

    def test_expanding_the_aperture_is_a_distinct_hypothesis(self):
        visible = self.visible.copy()
        visible[21:] = False
        report = self.case().check(self.top, self.bottom & visible, visible)
        self.assertAlmostEqual(report["actual"]["rejected_mm"], 1.6)
        self.assertAlmostEqual(report["possible"]["rejected_mm"], 0.0)
        self.assertAlmostEqual(report["actual"]["shortage"]["bias"], 0.6)

    def test_ambiguous_never_tightens_bounds(self):
        top = self.top.copy()
        top[11:17] = True
        lower = self.bottom.copy()
        lower[12:22] = True
        ref = self.case(top, lower)
        actual = self.case()
        self.assertTrue(np.all(ref.gaps[0] <= actual.gaps[0]))
        self.assertTrue(np.all(ref.gaps[1] >= actual.gaps[1]))
        self.assertTrue(np.all(ref.gaps[0] == 0.0))
        report = ref.check(top, self.bottom, self.visible)
        self.assertEqual(report["possible"]["rejected_mm"], 0.0)
        self.assertEqual(report["gap"]["mae"], 0.0)

    def test_all_exact_compatible_subsets(self):
        rng = np.random.default_rng(109)
        for _ in range(75):
            top = self.top & (rng.random(self.top.shape) > 0.37)
            lower = self.bottom & (rng.random(self.top.shape) > 0.29)
            hi = self.top | (rng.random(self.top.shape) > 0.97)
            lo = self.bottom | (rng.random(self.top.shape) > 0.99)
            test = window((top, hi), (lower, lo), self.visible, 2.0, 0.2)
            result = test.check(self.top, self.bottom, self.visible)
            self.assertEqual(result["possible"]["rejected_mm"], 0.0)
            if test.width:
                for key in ["upper", "lower", "height", "gap"]:
                    self.assertLess(result[key]["mae"], 1.0e-9)

    def test_missing_and_invalid_are_distinct(self):
        self.bottom[:] = False
        ref = self.case()
        self.assertEqual(ref.width, 0.0)
        z = ref.check(self.top, self.bottom, self.visible)
        self.assertIsNone(z["actual"]["shortage"])
        with self.assertRaises(ValueError):
            self.case(hi=~self.top)
        with self.assertRaises(ValueError):
            self.case(possible=~self.visible)
        with self.assertRaises(ValueError):
            ref.check(self.top, self.top, self.visible)
        with self.assertRaises(ValueError):
            ref.check(self.top, self.bottom, self.visible, allowance=np.nan)
        with self.assertRaises(ValueError):
            ref.check(self.top.astype(float), self.bottom, self.visible)
