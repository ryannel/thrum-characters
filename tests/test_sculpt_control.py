"""A fourth subject with conflicting hidden interiors and no private captures."""

from pathlib import Path
import tempfile
import importlib.util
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

    def test_withheld_rays_do_not_move_a_vertex_or_increase_support(self):
        self.recipe["stages"] = self.recipe["stages"][:3]

        def altered(recipe):
            for o, rgb, data in reel.observe(recipe):
                if o.name not in recipe["fit"]:
                    from dataclasses import replace

                    o = replace(o, z=o.z + 0.3, normal=-o.normal)
                yield o, rgb, data

        def result(adapter):
            row = run(self.recipe, self.bank, adapter=adapter)
            path = self.bank / "review" / (row["builds"]["both"] + ".json")
            return json.loads(path.read_text())

        original, changed = result(reel.observe), result(altered)
        self.assertEqual(original["glb"], changed["glb"])
        self.assertNotEqual(
            original["stats"]["views"]["Axial"], changed["stats"]["views"]["Axial"]
        )

    def test_catalog_uses_verified_manifests(self):
        self.recipe["stages"] = self.recipe["stages"][:1]
        row = run(self.recipe, self.bank, adapter=reel.observe)
        spec = importlib.util.spec_from_file_location(
            "sculpt_review", ROOT / "proof/80-surface/serve.py"
        )
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        server.SCULPT = self.bank / "review"
        key = row["builds"]["strict"]
        name = key + ".json"
        (server.SCULPT / "catalog" / name).write_text("{}")
        (entry,) = server.sculpt_catalog()
        self.assertEqual(
            (entry["key"], entry["fitCount"], entry["views"]), (key, 10, 12)
        )
        (server.SCULPT / name).write_text("{}")
        self.assertEqual(server.sculpt_catalog(), [])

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
