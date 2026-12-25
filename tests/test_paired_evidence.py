from pathlib import Path
import sys
import itertools
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.paired_evidence import compare, source_alerts, refusal
from inspection.visibility import dice


class Paired(unittest.TestCase):
    def test_exact_on_small_grids(self):
        r = np.random.default_rng(1284)
        for rep in range(90):
            a, b = r.random((2, 2, 4)) < 0.4
            q = r.random((2, 4))
            possible = q <= 0.8
            core = q < 0.2
            likely = q < 0.5
            z = compare(a, b, core, likely, possible)
            v = possible & ~core
            scores = []
            for subset in itertools.product((False, True), repeat=int(v.sum())):
                m = core.copy()
                m[v] = subset
                scores.append(dice(b, m) - dice(a, m))
            self.assertAlmostEqual(z.lower, min(scores))
            self.assertAlmostEqual(z.upper, max(scores))
            self.assertAlmostEqual(z.likely, dice(b, likely) - dice(a, likely))
            self.assertEqual(sum(z.counts), v.sum())

    def test_either_empty(self):
        a = np.zeros((1, 5), bool)
        b = ~a
        z = compare(a, b, a, a, b)
        self.assertEqual((z.lower, z.upper, z.verdict()), (-1.0, 1.0, "uncertain"))
        self.assertEqual(compare(a, a, a, b, b).verdict(), "stable")
        self.assertEqual(compare(b, a, a, a, a).verdict(), "improved")
        self.assertEqual(compare(b, a, b, b, b).verdict(), "regressed")

    def test_conditions(self):
        a = np.zeros((2, 3), bool)
        for m in [a[0], a[:, 1:], a.astype(int), a.reshape(3, 2)]:
            with self.assertRaises(ValueError):
                compare(a, m, a, a, a)
        with self.assertRaises(ValueError):
            compare(a, a, ~a, a, ~a)
        with self.assertRaises(ValueError):
            compare(a, a, a, ~a, a)
        with self.assertRaises(ValueError):
            compare(a, a, a, a, a).verdict(-0.1)

    def test_common_hole_may_not_change_paired_order(self):
        a = np.zeros((4, 4), bool)
        b = a.copy()
        b[:3] = 1
        z = compare(a, b, b, b, ~a)
        self.assertGreater(z.lower, 0.85)
        self.assertEqual(z.verdict(0.9), "uncertain")

    def test_hierarchy(self):
        m = np.ones((20, 20), bool)
        q = ~m
        p = m.copy()
        p[:15] = False
        z = source_alerts(
            m, m, "failed", dict(enamel=(q, q), opening=(p, m), whole=(m, m)), 0.2
        )
        self.assertTrue(z["enamel"]["blocked"])
        self.assertTrue(z["opening"]["blocked"])
        self.assertEqual(z["opening"]["excluded"], 0.0)
        self.assertFalse(z["whole"]["blocked"])
        self.assertFalse(
            source_alerts(m, m, "inspect", dict(enamel=(q, q)), 0.2)["enamel"][
                "blocked"
            ]
        )
        with self.assertRaises(ValueError):
            source_alerts(q, m, "failed", {}, 0.2)
        with self.assertRaises(ValueError):
            source_alerts(m, m, "failed", dict(hole=(m, q)), 0.2)

    def test_one_weaker_region_bars_the_entire_step(self):
        gain = dict(lower=0.15, likely=0.2, upper=0.3, reason=None)
        loss = dict(lower=-0.011, likely=0.01, upper=0.08, reason=None)
        records = dict(
            front=dict(regions={"lids": gain}), turn=dict(regions={"canine": loss})
        )
        self.assertEqual(refusal(records), [("turn", "canine")])
        self.assertEqual(refusal(records, 0.012), [])
        loss["reason"] = "missing support"
        self.assertEqual(refusal(records), [])
        self.assertEqual(refusal(dict(turn=records["turn"])), [("*", "unmeasured")])
        records["front"]["profile"] = [0.23, 0.29]
        records["turn"]["loss"] = {"incisor": 0.12}
        self.assertEqual(refusal(records), [("front", "profile"), ("turn", "incisor")])

    def test_corrupt_readings_are_errors(self):
        for row in [
            dict(profile=[0.26, np.nan]),
            dict(loss={"9": 1.1}),
            dict(regions={"x": dict(lower=0.1, likely=0.05, upper=0.1, reason=None)}),
        ]:
            with self.assertRaises(ValueError):
                refusal(dict(view={"regions": {}, **row}))
        with self.assertRaises(ValueError):
            refusal({})
