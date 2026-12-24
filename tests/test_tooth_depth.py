import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.tooth_depth import order, measure
from inspection.visibility import Evidence


class TestDepth(unittest.TestCase):
    def test_address_order_and_missing_site(self):
        side = np.array([[-3, 0, -18], [4, 0, -19], [1, 0, 0], [-1, 0, 0]])
        v = (
            side[:, None, :] + np.array([[0, 0, 0], [0.04, 0, 0], [0, 0.05, 0.01]])
        ).reshape(-1, 3)
        t = np.arange(12).reshape(4, 3)
        ids, center = order(v, t, each=2)
        np.testing.assert_array_equal(ids, [-2, 2, 1, -1])
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(v))
        np.testing.assert_array_equal(
            order(v[perm] + 11, np.argsort(perm)[t], each=2)[0], ids
        )
        self.assertRaises(ValueError, order, v, t[:-1], each=2)
        self.assertRaises(ValueError, order, v, np.array([[0, -1, 3]]), each=2)

    def setUp(self):
        # Left to right, visible tooth, local gum at 2 mm, gum over another
        # side at 35 mm, tongue, skin, bare background, lower tooth.
        a = np.ones((1, 7), bool)
        front = np.array([[5, 8, 8, 7, 1, 0, 6]])
        behind = np.array([[42.0, 35.0, 5.0, 20.0, 0.0, -10000.0, 9.0]])
        upper = np.array([[42.0, 37.0, 40.0, 38.0, 2.0, -10000.0, 9.2]])
        x = np.array([[-1.0, 8.0, 12.0, 3.0, 5.0, 0.0, 8.0]])
        ids = np.array([[-1, 1, -5, 2, 3, 0, 2]])
        self.data = (
            Evidence(a, a, a, 1.0),
            front == 5,
            front,
            upper,
            x,
            ids,
            behind,
            0.5,
            0.0,
        )

    def test_depth_and_side(self):
        info = measure(*self.data)
        p = info.stats
        self.assertEqual(p["core"], 1.75)
        self.assertEqual(
            p["profile"],
            dict(
                local_gum=0.25,
                remote_gum=0.25,
                opposite_gum=0.25,
                lost=1.5,
                skin=0.25,
                tongue=0.25,
                other_arch=0.25,
            ),
        )
        self.assertEqual(p["by_tooth"]["R5"]["deep"], 0.25)
        self.assertEqual(p["by_tooth"]["L1"]["gum"], 0.25)
        self.assertEqual(p["by_blocker"]["8"]["past_mm2"]["10"], 0.25)
        self.assertEqual(p["by_blocker"]["8"]["p10_50_90_mm"][1], 18.5)
        self.assertEqual(p["displaced"], 0.25)

    def test_bad_depth(self):
        fields = list(self.data)
        fields[6] = fields[6] + 1.0
        self.assertRaises(ValueError, measure, *fields)
        fields[6] = fields[6] - 2.0
        self.assertRaises(ValueError, measure, *fields)
        self.assertRaises(ValueError, measure, *self.data, limit=0.0)
