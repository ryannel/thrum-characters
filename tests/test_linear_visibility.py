import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.linear_visibility import Budget
from inspection.paired_evidence import compare


class BudgetTest(unittest.TestCase):
    def test_sufficient(self):
        gen = np.random.default_rng(413)
        solves = 0
        for n in range(430):
            core = gen.random((6, 11)) < 0.32
            possible = core | (gen.random(core.shape) < 0.32)
            before = gen.random(core.shape) < 0.52
            after = before ^ (gen.random(core.shape) < gen.uniform(0.01, 0.36))
            limit = Budget.from_masks(before, core, possible)
            d = int(after.sum() - before.sum())
            g = int((core & ~before & after).sum() - (possible & before & ~after).sum())
            threshold = gen.random() * 0.16
            cost, rhs = limit.loss(d, g, threshold)
            if np.all(cost <= rhs):
                solves += 1
                self.assertGreaterEqual(
                    compare(before, after, core, core, possible).lower,
                    -threshold - 1.0e-10,
                )
        self.assertGreater(solves, 30)

    def test_exact_on_known_added_core(self):
        a = np.array([True, False])
        b = Budget.from_masks(a, ~a, ~a)
        y, u = b.loss(1, 1, 0)
        self.assertTrue((y < u).all())
        self.assertTrue((b.loss(0, 0, 0)[0] == 0).all())

    def test_additive_terms(self):
        b = Budget(10, 4, 0.2, 0.6)
        c, u = b.loss([3.0, -4.0], [1.0, -2.0], 0.01)
        np.testing.assert_allclose(c.sum(1), b.loss(-1, -1, 0.01)[0])
        self.assertAlmostEqual(u, 0.14)

    def test_requires_support(self):
        a = np.zeros(4, bool)
        with self.assertRaises(ValueError):
            Budget.from_masks(a, a, ~a)
        with self.assertRaises(ValueError):
            Budget.from_masks(a, ~a, a)
        with self.assertRaises(ValueError):
            Budget(1, 2, 0.0, 1.0).loss(-2, 1, 0.1)
