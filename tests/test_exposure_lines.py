import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.exposure_lines import stations, cross, summarize, paired, Extent


class ExposureLines(unittest.TestCase):
    def setUp(self):
        y = np.indices((45, 61))[0]
        self.m = dict(
            whole=(y >= 5) & (y < 43),
            opening=(y >= 14) & (y < 38),
            upper=(y >= 19) & (y < 29),
            lower=(y >= 32) & (y < 36),
            lower_only=(y >= 28) & (y < 41),
            gum=(y >= 14) & (y < 19),
        )
        self.col = stations(self.m["opening"], 0.5)

    def test_isolate_tissue_from_rigid_position(self):
        x = cross(self.m, self.col, 0.5)
        for k, r in dict(
            top=7,
            bottom=19,
            upper_lip=4.5,
            above=2.5,
            gum=2.5,
            lower_visible=2,
            lower_raw=14,
            lower_obscured=2,
        ).items():
            np.testing.assert_array_equal(x[k], r)
        changed = {k: np.roll(m, 1, axis=0) for k, m in self.m.items()}
        y = cross(changed, self.col, 0.5)
        a = paired(x, y)
        self.assertEqual(a["upper_tip"]["median"], 0.5)
        self.assertEqual(a["above"]["median"], 0.0)

    def test_hidden_and_fragmented(self):
        self.m["lower"][:] = False
        self.m["upper"][22:24] = False
        x = summarize(cross(self.m, self.col, 0.5))
        self.assertEqual(x["lower_visible"]["median"], 0)
        self.assertEqual(x["lower_tip"]["median"], None)
        self.assertEqual(x["upper_visible"]["median"], 4)
        self.assertEqual(x["upper_tip"]["median"], 14.5)

    def test_reject_incomplete_or_reordered_inputs(self):
        a = self.m["upper"]
        with self.assertRaises(ValueError):
            stations(a & False, 0.5)
        for col in ([-1], [62], [1, 1], [3, 2], np.array([2, 1], np.uint32), [1.1]):
            with self.assertRaises(ValueError):
                Extent.read(a, col, 0.5)
        with self.assertRaises(ValueError):
            cross(dict(self.m, upper=a[:-1]), self.col, 0.5)
        with self.assertRaises(ValueError):
            paired({"a": a}, {})
