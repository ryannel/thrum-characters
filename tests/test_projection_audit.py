"""One-to-one assignments, occlusion attribution and missing support."""

from itertools import combinations
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.projection_audit import Layers, ordered_bound, rates


class Projection(unittest.TestCase):
    def test_partial_order_brute_force(self):
        for seed in range(24):
            m, n = 1 + seed % 5, 1 + (seed // 5)
            a = np.random.default_rng(seed).integers(0, 7, (m, n))
            best = max(
                sum(a[i, j] for i, j in zip(x, y))
                for size in range(min(m, n) + 1)
                for x in combinations(range(m), size)
                for y in combinations(range(n), size)
            )
            val, ids = ordered_bound(a)
            active = [i for i in ids if i is not None]
            self.assertEqual(active, sorted(set(active)))
            self.assertEqual(val, best)
            self.assertEqual(
                val, sum(a[i, j] for i, j in enumerate(ids) if j is not None)
            )

    def test_distinguish_shifted_label_and_merged_crown(self):
        a = np.array([[5, 5, 5, 5]])
        r = {1: np.array([[1, 1, 0, 0]], bool), 2: np.array([[0, 0, 1, 1]], bool)}
        for visible, expected in [
            (np.array([[2, 2, 3, 3]]), 100),
            (np.array([[2, 2, 2, 2]]), 50),
        ]:
            p = Layers(a, visible, visible, {i: visible == i for i in r})
            s = rates(p.audit(r))
            self.assertEqual(s["visible_any"], 100)
            self.assertEqual(s["visible_ordered"], expected)
            self.assertLess(s["visible_fixed"], 100)
        self.assertEqual(ordered_bound(np.array([[0, 8], [9, 0]]))[0], 9)

    def test_blockers(self):
        a = Layers(
            np.array([[5, 5, 1, 7, 0]]),
            np.array([[1, 2, 0, 0, 0]]),
            np.array([[1, 2, 1, 1, 0]]),
            {1: np.array([[1, 1, 1, 1, 0]], bool)},
        )
        r = {1: np.ones((1, 5), bool)}
        d = a.audit(r)
        self.assertEqual(
            d["by_rank"][1]["parts"],
            dict(off_ray=1, other_crown=1, blocked=2, matched=1),
        )
        self.assertEqual(d["by_rank"][1]["blockers"], {1: 1, 7: 1})
        self.assertEqual(rates(d)["upper_fixed"], 60.0)
        self.assertEqual(rates(d)["isolated_fixed"], 80.0)
        a.isolated[1][0, 0] = False
        with self.assertRaises(ValueError):
            a.audit(r)

    def test_double_labels_do_not_count(self):
        y = np.array([[1, 2, 3]])
        a = Layers(np.full(y.shape, 5), y, y, {1: y == 1, 2: y == 2})
        r = a.audit({1: y <= 2, 2: y >= 2})
        self.assertEqual(r["n"], 2)
        self.assertEqual(r["overlap"], 1)
        self.assertEqual(r["visible"]["fixed"], 1)
        with self.assertRaises(ValueError):
            a.audit({1: y > 0, 2: y > 0})
