"""Calibrated depth discontinuities at the lid margin and deep tissue exposure."""

import unittest
from pathlib import Path
import sys
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.eye_depth import measure, classify, trace


class Surface(unittest.TestCase):
    def setUp(self):
        codes = np.full((17, 29), 13, dtype="u1")
        codes[4:13, 3:26] = 11
        codes[5:12, 4:25] = 14
        codes[6:11, 11:16] = 15
        codes[8, 13] = 16
        self.f = SimpleNamespace(part=codes, depth=np.full(codes.shape, 1.0))

    def test_shallow_band_is_not_deep(self):
        self.f.part[6:10, 24] = 1
        self.f.depth[6:10, 24] = -0.5
        rec = measure(self.f, 0.25)
        self.assertAlmostEqual(rec["lining"], 0.25)
        self.assertAlmostEqual(rec["risk"], 0.0)
        self.assertAlmostEqual(rec["iris"], 25 * 0.25**2)
        self.assertAlmostEqual(rec["p95"], 1.5)

    def test_deep_material_or_drop_flags_once(self):
        self.f.part[5:11, 24] = 1
        self.f.part[8:11, 24] = 3
        self.f.depth[5:10, 24] = -9.0
        rec = measure(self.f, 0.25)
        self.assertEqual(rec["tunnel"], 5 * 0.25**2)
        self.assertEqual(rec["risk"], 6 * 0.25**2)
        self.assertEqual(rec["deep"], 3 * 0.25**2)
        self.assertEqual(rec["p95"], 10.0)

    def test_reject_clipped_eye_and_allow_closure(self):
        self.f.part[0, 2] = 11
        with self.assertRaises(ValueError):
            measure(self.f, 0.1)
        self.f.part[:] = 13
        self.assertEqual(measure(self.f, 0.1)["opening"], 0.0)

    def test_ancestry_preserves_wet_order(self):
        b = np.arange(20).reshape(5, 4)
        a = np.vstack([b[0], np.arange(20, 32).reshape(3, 4)])
        t = np.array([[0, 1, 5, 4], [12, 13, 17, 16], [0, 20, 21, 1], [32, 33, 34, 35]])
        parent = np.array([0, 1, 2, 3, -1, -1, -1])
        part = np.array([0, 0, 0, 0, 1, 2, 3])
        self.assertEqual(
            classify(t, a, b, part, parent).tolist(), [1, 4, 10, 13, 14, 15, 16]
        )
        parent[1] = -1
        with self.assertRaises(ValueError):
            classify(t, a, b, part, parent)

    def test_visible_surface_precedes_deeper_lining(self):
        t = np.array([[-3, -3, 0], [3, -3, 0], [0, 3, 0]], float)
        v = np.vstack([t, t + [0, 0, 1]])
        f, h = trace(
            v,
            np.arange(6).reshape(2, 3),
            np.uint8([4, 14]),
            np.zeros(3),
            np.eye(3),
            200,
            20.0,
        )
        self.assertGreater(measure(f, h)["globe"], 15.0)
        self.assertEqual(measure(f, h)["deep"], 0.0)
