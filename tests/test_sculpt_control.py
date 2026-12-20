"""A fourth subject with conflicting hidden interiors and no private captures."""

from pathlib import Path
import tempfile
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "proof/81-sculpt"
sys.path[:0] = [str(ROOT / "pipeline"), str(STUDY)]
from sculpt.job import run  # noqa: E402
from sculpt.calibrate import align  # noqa: E402
import reel  # noqa: E402


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.recipe = json.loads((STUDY / "reel.json").read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name)

    def test_ten_observations_cannot_see_stop(self):
        for (a, x, _), (b, y, _) in zip(
            reel.observe(self.recipe), reel.observe(self.recipe, True), strict=True
        ):
            if a.name == "Axial":
                self.assertEqual((a.valid != b.valid).sum(), 540)
            else:
                for left, right in [
                    (a.valid, b.valid),
                    (a.normal, b.normal),
                    (a.z, b.z),
                    (x, y),
                ]:
                    np.testing.assert_array_equal(left, right)

    def test_no_withheld_anchor(self):
        with self.assertRaisesRegex(ValueError, "Withheld"):
            align([], [], ["Axial"], self.recipe["fit"], [], 1)

    def test_holdout_and_reuse(self):
        self.recipe["stages"] = self.recipe["stages"][:1]
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            first = run(self.recipe, self.bank, adapter=reel.observe)
            again = run(self.recipe, self.bank, adapter=reel.observe)
        self.assertEqual(first["builds"], again["builds"])
        self.assertTrue(all(s["state"] == "reuse" for s in again["stages"]))
        entry = json.loads(
            (self.bank / "review" / (first["builds"]["strict"] + ".json")).read_bytes()
        )
        self.assertEqual(
            [f["name"] for f in entry["frames"] if not f["used"]],
            ["New angle", "Axial"],
        )
        self.assertGreater(entry["stats"]["views"]["New angle"]["iou"], 0.9)
        self.assertGreater(entry["stats"]["views"]["Axial"]["outside"], 500)

    def test_witness_cannot_seed_fit(self):
        self.recipe["stages"] = self.recipe["stages"][-1:]
        with self.assertRaisesRegex(ValueError, "Witness"):
            run(self.recipe, self.bank, adapter=reel.observe, plan=True)

    def test_missing_private_file_is_not_a_request(self):
        r = json.loads((STUDY / "orla.json").read_text())
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            for plan in [False, True]:
                report = run(r, self.bank, plan=plan)
                self.assertEqual(len(report["issues"]), 3)
                self.assertTrue(any("orla/depth.png" in x for x in report["issues"]))
                self.assertFalse(report["providerRequests"])
                self.assertEqual(list(self.bank.iterdir()), [])
