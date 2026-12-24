"""Calibrating a camera on the labels it is intended to judge can reverse the order."""

from pathlib import Path
import sys
import unittest
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.rank_guard import sensitivity, alternative, gate


def trial(ids, value):
    q = {key: [0.0, value] for key in ids}
    return dict(
        observations=3,
        total=dict(rms=value, n=3),
        errors={"left": q},
        by_view={"left": dict(rms=value, n=3)},
    )


class Rank(unittest.TestCase):
    def setUp(self):
        self.x = trial(["L1", "L2", "L3"], 4.0)
        self.y = trial(["M", "L1", "L2"], 7.0)
        self.cases = {
            "fixed": dict(ordinal=self.x, left=self.y),
            "refit": dict(ordinal=self.x, left=trial(["M", "L1", "L2"], 3.9)),
        }

    def test_reversal(self):
        out = sensitivity(self.cases, "left", ground_truth=True)
        self.assertEqual(out["status"], "hold")
        self.assertEqual(out["failures"], ["failed_control_refit", "reversal"])
        self.cases["refit"]["left"] = self.y
        self.assertEqual(sensitivity(self.cases, "left")["status"], "checked")

    def test_missing_coverage(self):
        a = deepcopy(self.cases)
        a["refit"]["left"]["errors"]["left"]["R2"] = [0.0, 2.0]
        with self.assertRaises(ValueError):
            sensitivity(a, "left")
        self.cases["fixed"]["left"]["observations"] = 4
        with self.assertRaises(ValueError):
            sensitivity(self.cases, "left")
        with self.assertRaises(ValueError):
            alternative("R1", "left")
        with self.assertRaises(ValueError):
            alternative("X2", "front")

    def test_guard_propagates(self):
        check = {
            "known": {
                "left": sensitivity(self.cases, "left", ground_truth=True),
                "right": {"status": "checked"},
            }
        }
        pack = dict(
            fit=dict(teeth=self.x),
            held=dict(left=dict(prediction=self.x, fit=dict(teeth=dict(errors={})))),
        )
        self.assertEqual(gate(pack, check)["status"], "hold")
        check["known"]["left"] = {"status": "checked"}
        self.assertEqual(gate(pack, check)["status"], "checked")
        pack["held"]["left"]["prediction"] = trial(["L1", "L2", "L3"], 8.0)
        self.assertEqual(gate(pack, check)["issues"][0]["stage"], "prediction")
        pack["held"]["left"]["fit"]["teeth"] = self.x
        with self.assertRaises(ValueError):
            gate(pack, check)
