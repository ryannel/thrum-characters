"""An upstream mismatch and an inactive constraint require different actions."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.evidence_gate import identities, decision, rigid_comparison


class Evidence(unittest.TestCase):
    def setUp(self):
        item = dict(used=True, number=3, index=0, disputed=[])
        self.row = dict(
            index=0,
            used=True,
            initial_rows=35,
            initial_gradient=0.1,
            unstable=False,
            models=dict(recorded=item, a=item.copy(), b=item.copy()),
        )
        self.sources = dict(
            points={
                "A": dict(
                    views={"front": dict(fixed=[3, 4]), "side": dict(fixed=[0, -5])}
                )
            },
            means={"fixed": dict(n=2)},
        )
        self.control = dict(
            samples={"front": ["A"], "side": ["A"]},
            seam=dict(fixed=dict(n=2, rms=3)),
            source=dict(fixed=dict(n=2, rms=5)),
            material=dict(fixed=dict(n=2, max=1e-8)),
        )

    def test_patch_changed_when_only_lenses_vary(self):
        self.assertEqual(identities(self.row, ["a", "b"])["cause"], "stable")
        self.row["models"]["b"]["number"] = 4
        self.row["unstable"] = True
        self.assertEqual(identities(self.row, ["a", "b"])["changes"], ["b"])
        self.assertEqual(identities(self.row, ["a"])["cause"], "stable")
        self.row["models"]["b"]["index"] = 1
        with self.assertRaises(ValueError):
            identities(self.row, ["a", "b"])

    def test_support_loss_vs_changed_label(self):
        self.row["models"]["a"].update(used=False, disputed=["single view"])
        result = identities(self.row, ["a", "b"])
        self.assertEqual(result["cause"], "admission")
        self.assertFalse(result["changes"])
        self.row["models"]["recorded"]["used"] = False
        self.row["used"] = False
        self.assertEqual(identities(self.row, ["a", "b"])["cause"], "unused")

    def test_missing_path(self):
        with self.assertRaises(ValueError):
            identities(self.row, [])
        with self.assertRaises(ValueError):
            identities(self.row, ["recorded"])
        self.row["initial_rows"] = 0
        with self.assertRaises(ValueError):
            identities(self.row, ["a"])

    def pair(self, c):
        return rigid_comparison(self.sources, [self.control, c], "fixed")

    def test_reconstruct_control(self):
        c = deepcopy(self.control)
        c["seam"]["fixed"]["rms"] = 4
        r = self.pair(c)
        self.assertEqual((r["count"], r["low"], r["high"]), (2, 3, 4))
        self.assertAlmostEqual(r["rms"], 5)
        c["source"]["fixed"]["rms"] = 1
        with self.assertRaises(ValueError):
            self.pair(c)
        c = deepcopy(self.control)
        c["material"]["fixed"]["max"] = 0.2
        with self.assertRaises(ValueError):
            self.pair(c)

    def test_wrong_support_even_with_identical_values(self):
        c = deepcopy(self.control)
        self.sources["points"]["B"] = self.sources["points"]["A"]
        c["samples"]["side"] = ["B"]
        self.assertEqual(self.pair(c)["reason"], "different observations")
        c["samples"]["side"] = ["A", "A"]
        with self.assertRaises(ValueError):
            self.pair(c)
        c["samples"]["side"] = []
        self.assertEqual(self.pair(c)["reason"], "coverage")

    def test_scoped_review(self):
        report = {"rows": {}}
        item = dict(
            stage="acquisition", reason="wrong_view", in_scope=False, result="hold"
        )
        report["rows"]["bad"] = {"attribution": item}
        with self.assertRaises(ValueError):
            decision(report)
        test = dict(
            stage="registration", reason="anchors", in_scope=True, result="unknown"
        )
        report["rows"]["keep"] = {"attribution": test}
        self.assertEqual(decision(report)["state"], "insufficient")
        test.update(result="checked")
        self.assertEqual(decision(report)["state"], "review")
        item.update(in_scope=True)
        self.assertEqual(decision(report)["state"], "investigate")
