import unittest
import numpy as np
from pipeline.inspection.seal_visibility import measure


class Oral(unittest.TestCase):
    def setUp(self):
        self.p = np.ones((40, 61), dtype="B")

    def test_isolated_lining(self):
        mark = self.p == 0
        mark[15, 16:30] = True
        a = measure(self.p, 0.1, mark)
        self.assertEqual(a["state"], "occluded")
        self.assertEqual(a["areas"]["lining"]["area"], 0.14)
        self.assertIsNone(a["areas"]["oral"]["box"])

    def test_separate_rays(self):
        self.p[8:11, 20:30] = 5
        self.p[14:16, 20:28] = 6
        self.p[20:21, 20:22] = 8
        self.p[22, 33] = 7
        a = measure(self.p, 0.1)
        self.assertEqual(a["state"], "visible")
        rows = a["areas"]
        self.assertEqual(rows["oral"]["box"], [20, 8, 33, 22])
        self.assertEqual(rows["oral"]["area"], 0.49)
        self.assertEqual(rows["enamel"]["area"], 0.46)
        self.assertEqual(rows["enamel"]["largest"], 0.3)
        self.assertEqual(rows["enamel"]["peak"], 0.3)
        self.assertEqual(rows["tongue"]["samples"], 1)
        self.assertEqual(rows["gum"]["samples"], 2)

    def test_unscorable(self):
        self.p[1, 0] = 6
        for bad in (self.p, np.zeros_like(self.p), self.p.astype("f"), self.p + 10):
            with self.assertRaises(ValueError):
                measure(bad, 0.1)
        self.p[1, 0] = 1
        with self.assertRaises(ValueError):
            measure(self.p, 0.0)
        with self.assertRaises(ValueError):
            measure(self.p, 0.1, self.p)
