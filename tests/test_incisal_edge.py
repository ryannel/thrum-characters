import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.incisal_edge import lower_boundary, difference
from inspection.visibility import Evidence


def shot(shift=0, hidden=False, stray=False):
    image = np.full((220, 230, 3), 146, "B")
    image[35:187, 23:199] = 17
    mask = np.zeros(image.shape[:2], bool)
    open_mask = mask.copy()
    open_mask[35:187, 23:199] = True
    if not hidden:
        mask[35 : 81 + shift, 39:181] = True
    if stray:
        mask[144:167, 85:157] = True
    image[mask] = 207
    return image, mask, open_mask


def edge(shift=0, hidden=False, stray=False):
    image, mask, open_mask = shot(shift, hidden, stray)
    return lower_boundary(image, *[Evidence(m, m, m, 1.0) for m in (mask, open_mask)])


class EdgeTests(unittest.TestCase):
    def test_exact_and_displaced(self):
        a, b = edge(), edge(-25)
        self.assertTrue(difference(a, b)["eligible"])
        self.assertEqual(difference(a, b)["median"], -25.0)
        self.assertEqual(difference(b, a)["median"], 25.0)
        self.assertEqual(difference(a, a)["p90"], 0.0)

    def test_stray_molar_and_missing_enamel(self):
        self.assertEqual(difference(edge(), edge(5, stray=True))["median"], 5.0)
        for extra in [False, True]:
            d = difference(edge(), edge(0, True, extra))
            self.assertFalse(d["eligible"])
            self.assertNotIn("median", d)

    def test_coverage_cannot_come_from_disjoint_support(self):
        ref = edge()
        a, b = edge(6), edge(8)
        a.valid[103:] = False
        b.valid[:103] = False
        self.assertTrue(difference(ref, a)["eligible"])
        self.assertFalse(difference(ref, a, b)["eligible"])

    def test_refuse_flat_and_inconsistent_evidence(self):
        image, mask, opening = shot()
        image.fill(155)
        a = Evidence(mask, mask, mask, 1.0)
        b = Evidence(opening, opening, opening, 1.0)
        self.assertFalse(lower_boundary(image, a, b).valid.any())
        with self.assertRaises(ValueError):
            lower_boundary(image, b, a, blur=0.0)
        with self.assertRaises(ValueError):
            lower_boundary(image, Evidence(mask, mask, ~mask, 1.0), b)
