"""Small, offline geometric controls. No photographs, trained network or Blender required."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from thrum_pipeline.buildings.city import edit, frontages
from thrum_pipeline.buildings.city.harbour import estimate, party, plan, project, scan
from thrum_pipeline.receipts import sha256_file

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "examples" / "buildings" / "harbour"


def read(path):
    return json.loads(path.read_text())


class MerchantRow(unittest.TestCase):
    def setUp(self):
        self.layout = read(KIT / "layout.json")
        self.look = read(KIT / "style.json")

    def test_house_summary(self):
        lots = plan.plans(self.layout, self.look)
        self.assertEqual([p.offset for p in lots], [0, 8.6, 15.4, 24.8])
        self.assertEqual([len(p.levels) for p in lots], [3, 3, 4, 3])
        self.assertEqual(sum(sum(map(len, p.lot["floors"])) for p in lots), 32)
        self.assertEqual(lots[-1].lot["dormers"], [])
        self.assertGreater(lots[1].top, 14.93)
        self.assertNotIn("gable", self.layout["lots"][0])
        with self.assertRaisesRegex(ValueError, "exterior"):
            plan.plans(self.layout, self.look, ["Slip"])

    def test_bad_openings_and_caps(self):
        for index, key, value in [
            (0, "dormers", [1.21, 1.9]),
            (1, "attic", [6.6, 11.0, 1.5, 1.8]),
            (1, "dormers", [2.98]),
            (1, "gable", None),
            (0, "floors", [[[1, 5, 1.3, 1], [1.99, 5, 1.1, 1]]]),
            (1, "id", "Pier"),
            (1, "id", "../bad"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                draft = read(KIT / "layout.json")
                draft["lots"][index][key] = value
                frontages.validate(draft, self.look)

    def test_missing_street_address_stays_unresolved(self):
        for key, value in [
            ("length", 31),
            ("count", 5),
            ("issues", [{"reason": "review party wall"}]),
            ("cuts", [0, 9.0, 15.4, 24.8, 32.8]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                frontages.validate({**self.layout, key: value}, self.look)

    def test_address_inventory_and_edits(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            frontages.author(KIT / "across.json", path)
            inv = edit.inventory(path)
            dock = inv["lots"]["N01/Slip"]
            self.assertEqual(dock["editable"], ["frame", "label", "trade", "wall"])
            self.assertIn("paint", inv["lots"]["S01/M01"]["editable"])
            self.assertEqual(len(inv["lots"]), 8)
            grid, entries = edit.recipes(path)

            def patch(fields):
                return edit.change(
                    grid,
                    entries,
                    {
                        "base": inv["base"],
                        "edits": [dict(address="N01/Slip", set=fields)],
                    },
                )

            with self.assertRaises(ValueError):
                patch({"paint": "Olive"})
            self.assertEqual(patch({"trade": "Cafe", "wall": "f4eedc"}), ["N01"])
            self.assertEqual(entries["N01"][1]["lots"][1]["trade"], "Cafe")
            self.assertEqual(edit.inventory(path), inv)

    def test_projection_roundtrip(self):
        x, z = np.meshgrid(np.linspace(0, 40, 9), np.linspace(0, 15, 4))
        for mode, curve in [
            ("flat", 0),
            ("cylinder", 1.14),
            ("perspective", -0.75),
            ("perspective", 0.62),
        ]:
            p = project.Plate(
                (139, 826), (1880, 789), 40, mode, curve, 0.46, (0.026, -0.036)
            )
            u, v = p.project(x, z)
            xx, zz = p.unproject(u, v)
            np.testing.assert_allclose(xx, x, atol=1e-7)
            np.testing.assert_allclose(zz, z, atol=1e-7)
            np.testing.assert_allclose(p.project(0.0, 0.0), (139.0, 826.0))
            np.testing.assert_allclose(p.project(40.0, 0.0), (1880.0, 789.0))

    def test_bad_photo_controls(self):
        image = np.zeros((71, 270, 3), np.uint8)
        for endpoints in [
            [[260, 60], [1, 60]],
            [[0, 60], [120, 60]],
            [[0, 60], [260, 74]],
            [[0, 60], [np.nan, 60]],
        ]:
            with self.assertRaises(ValueError):
                project.anchors(image, dict(baseline=endpoints))
        with self.assertRaises(ValueError):
            project.Plate((1, 60), (260, 60), 20, "cylinder", 2.4, 0.85, (0.0, 0.0))

    def test_wall_divisions_from_flat_swatches(self):
        p = project.Plate((0, 600), (960, 600), 20, "flat", 0, 0.5, (0, 0))
        plate = np.full((1104, 960, 3), (82, 116, 224), np.uint8)
        plate[:, 384:] = [209, 165, 73]
        cuts, peaks = party.split(plate, p, np.empty((0, 5)))
        self.assertEqual(len(cuts), 3)
        self.assertAlmostEqual(cuts[1], 8, delta=0.035)
        self.assertEqual(len(peaks), 1)

    def test_repeated_bay_inference_retains_flags(self):
        lower = np.array([[x, 5.7, 1.2, 1.8, 0.89] for x in [9, 11, 13]])
        upper = np.array([[9, 9, 1.2, 1.4, 0.28], [13, 9, 1.2, 1.4, 0.74]])
        floors, flags = estimate.pack([lower, upper], 8, 14)
        self.assertEqual(floors[1][1], [3, 8.3, 1.2, 1.4])
        self.assertEqual(
            Counter(r["state"] for r in flags), dict(observed=4, inferred=1, review=1)
        )
        self.assertNotIn("measurement", flags[4])
        with self.assertRaisesRegex(ValueError, "missing"):
            estimate.pack([lower, upper[:1]], 8, 14)

    def test_cached_artifacts_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            file = folder / "wall.png"
            file.write_bytes(b"first")
            (folder / "evidence.json").write_text(
                json.dumps({"files": {file.name: sha256_file(file)}})
            )
            file.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "manifest"):
                scan.evidence(folder)
