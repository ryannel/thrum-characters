"""Independently moving one feature must give a different trace to moving a camera."""

from pathlib import Path
import sys
import unittest
import numpy as np
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.view_conflict import Constellation
from inspection.tooth_junctions import junction, ordered
from tests.test_ray_consistency import lens


class MultiView(unittest.TestCase):
    def setUp(self):
        self.c = {str(i): lens(a) for i, a in enumerate((0, 43, -55, 74))}
        self.center = np.array([0.0, 1530.0, 29.0])
        self.p = np.random.default_rng(42).normal(size=(7, 3)) * 6 + self.center
        self.xy = {
            k: {str(i): v.copy() for i, v in enumerate(c.project(self.p)[:, :2])}
            for k, c in self.c.items()
        }

    def report(self):
        return Constellation(self.c, self.xy, self.center).test(floors=False)

    def test_exact(self):
        r = self.report()
        for v in r["means"].values():
            self.assertEqual(v["n"], 28)
            self.assertLess(v["max"], 1.0e-6)
        for k, w in r["points"].items():
            self.assertTrue(w["observable"])
            np.testing.assert_allclose(w["point"], self.p[int(k)], atol=1.0e-7)

    def test_common_and_specific(self):
        for v in self.xy["1"].values():
            v += np.array([-18.0, 10.0])
        a = self.report()
        self.assertGreater(a["means"]["fixed"]["rms"], 4.0)
        self.assertLess(a["means"]["excluded_point"]["rms"], 0.5)
        self.assertLess(a["means"]["predicted_adjusted"]["rms"], 1.0)
        self.xy["2"]["1"] += np.array([12.0, -21.0])
        b = self.report()
        for k, m in b["points"]["1"]["views"].items():
            adj = b["points"]["1"]["views"][k]["predicted_adjusted"]
            old = a["points"]["1"]["views"][k]["predicted_adjusted"]
            if k == "2":
                np.testing.assert_allclose(
                    np.subtract(adj, old), [-12.0, 21.0], atol=1.0e-6
                )
        self.assertGreater(b["means"]["excluded_point"]["max"], 10.0)

    def test_uncertain(self):
        tab = {k: v for k, v in self.xy.items() if k in ["0", "1"]}
        r = Constellation(self.c, tab, self.center).test(floors=False)
        self.assertEqual(r["means"]["predicted"]["n"], 0)
        self.assertEqual(r["means"]["fixed"]["n"], 14)
        tab["1"] = tab["0"]
        cam = {"0": self.c["0"], "1": self.c["0"]}
        r = Constellation(cam, tab, self.center).test(floors=False)
        self.assertEqual(r["means"]["fixed"]["n"], 0)
        self.assertTrue(all(not w["observable"] for w in r["points"].values()))
        self.xy["1"]["0"][0] = np.inf
        self.assertRaises(ValueError, self.report)
        self.assertRaises(
            ValueError, Constellation, self.c, {"0": self.xy["0"]}, self.center
        )
        self.assertRaises(ValueError, Constellation, self.c, {"ghost": {}}, self.center)


class Seams(unittest.TestCase):
    def region(self, x, n=31, jaw=5):
        m = np.zeros((80, 267), bool)
        m[21:65, x : x + n] = True
        return SimpleNamespace(core=m, likely=m, possible=m, arch=jaw, agreement=0.94)

    def test_image_order_independent_of_segment_order(self):
        rs = [self.region(60 + 32 * i) for i in [3, 0, 2, 1]]
        t, n = ordered(rs, 0.16, 0, [124.0, 20.0])
        self.assertEqual(n, {0: 2, 1: -2, 2: 1, 3: -1})
        self.assertEqual(t[0]["segs"], (3, 2))
        np.testing.assert_allclose(t[0]["xy"], [123.0, 64.5])
        self.assertEqual(t[0]["samples"], 9)
        self.assertEqual(sorted(t), [-1, 0, 1])
        a, b = ordered(rs, 0.16, -1)
        self.assertEqual(sorted(a), [1, 2, 3])
        self.assertEqual(b[1], 1)
        a, b = ordered(rs + [self.region(188, 10)], 0.16, 1)
        self.assertEqual(sorted(a), [-3, -2, -1])
        self.assertNotIn(4, b)

    def test_do_not_bridge_absent_evidence(self):
        rs = [self.region(61), self.region(93, 31, 6), self.region(125)]
        self.assertFalse(ordered(rs, 0.16, 0, [110.0, 23.0])[0])
        self.assertFalse(ordered(rs, 0.16, 0, [8.0, 23.0])[0])
        self.assertRaises(ValueError, ordered, rs, 0.16, 0)
        self.assertRaises(ValueError, junction, rs[0].likely, rs[1].likely[:-1], 0.2)


if __name__ == "__main__":
    unittest.main()
