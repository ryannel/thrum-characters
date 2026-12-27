"""Public offline tests for terrace recipes, evidence, scene packing and motion."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thrum_pipeline.buildings.city import amend, capture, fit, recipe, rectify, survey
from thrum_pipeline.buildings.city.compile import cache_hit, fingerprint
from thrum_pipeline.buildings.city.plan import plans, RUN
from thrum_pipeline.buildings.city.research.cmp import matches, metrics, split
from thrum_pipeline.receipts import sha256_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "buildings" / "terrace"


def load(path):
    return json.loads(path.read_text())


def drawn():
    """Two deliberately different shop houses at fifty pixels per metre."""
    image = np.full((740, 740, 3), 255, np.uint8)
    image[170:720, 20:370] = [159, 192, 218]
    image[20:720, 370:720] = [131, 171, 210]
    image[540:720, 20:720] = [33, 72, 81]
    for x in (100, 240, 450, 590):
        for y in (390, 240, 90) if x >= 370 else (390, 240):
            image[y : y + 80, x : x + 50] = [41, 52, 50]
    return image, dict(cuts=[20, 370, 720], grade=720, band=540)


class Terraces(unittest.TestCase):
    def test_seed_and_independent_local_coordinates(self):
        layout, style = recipe.recipe(0)
        self.assertEqual(layout, load(EXAMPLE / "layout.json"))
        self.assertEqual(style, load(EXAMPLE / "style.json"))
        for seed in range(40):
            layout, style = recipe.recipe(seed)
            row = plans(layout, style, ["M03"])
            self.assertEqual(len(row), 6)
            self.assertAlmostEqual(row[-1].offset + row[-1].w, 42, places=5)
            self.assertEqual([p.id for p in row if p.mode == "full"], ["M03"])
            hero = row[2]
            self.assertEqual(len(hero.polygon), 6)
            self.assertLess(hero.elbow, hero.w)
            self.assertAlmostEqual(hero.polygon[-1][1], hero.depth + hero.extra)
            for stair in hero.stairs:
                self.assertEqual(stair["risers"] % 2, 0)
                self.assertLessEqual(stair["rise"], 0.190001)
                self.assertAlmostEqual((stair["risers"] / 2 - 1) * stair["going"], RUN)
                self.assertAlmostEqual(
                    stair["risers"] * stair["rise"], stair["to_m"] - stair["from_m"]
                )
            self.assertEqual(layout, recipe.recipe(seed)[0])

    def test_validation_precedes_build(self):
        src, style = recipe.recipe(1)
        for key, value in [
            ("id", "../House"),
            ("id", "Road"),
            ("width", 2),
            ("id", "M02"),
            ("floors", []),
            ("floors", [[[float("nan"), 4, 1, 1]]]),
        ]:
            layout = deepcopy(src)
            layout["lots"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                plans(layout, style)
        with self.assertRaisesRegex(ValueError, "Missing"):
            plans(src, style, ["M99"])
        with self.assertRaisesRegex(ValueError, "6.7 m"):
            plans(src, style, ["M01"])
        self.assertTrue(plans(src, style, ["M02"])[1].through_shop)
        style["lots"][1]["extras"] = ["shutter"]
        with self.assertRaisesRegex(ValueError, "shutter"):
            plans(src, style, ["M02"])
        style["lots"][1].pop("extras")
        style["lots"][0]["corner"] = True
        with self.assertRaisesRegex(ValueError, "return"):
            plans(src, style)

    def test_bad_cache_does_not_replace_an_edit(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            key = fingerprint({"b": [2], "a": 1})
            self.assertEqual(key, fingerprint(dict(a=1, b=[2])))
            self.assertIsNone(cache_hit(path, key))
            rec = {"key": key}
            for fmt, file in [("glb", "building.glb"), ("blend", "master.blend")]:
                (path / file).write_bytes(b"baseline")
                rec[fmt + "_sha256"] = sha256_file(path / file)
            (path / "building.json").write_text(json.dumps(rec))
            self.assertEqual(cache_hit(path, key), rec)
            (path / "master.blend").write_bytes(b"mine")
            with self.assertRaisesRegex(ValueError, "Preserve edits"):
                cache_hit(path, key)
            self.assertEqual((path / "master.blend").read_bytes(), b"mine")

    def test_provider_is_opt_in(self):
        with (
            tempfile.TemporaryDirectory() as name,
            patch(
                "thrum_pipeline.capture.nano_banana.generate_nano_banana_image"
            ) as generate,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "online"):
                capture.capture(Path(name), ["row"])
            generate.assert_not_called()

    def test_drawing_and_fit(self):
        image, calibration = drawn()
        measured, _ = survey.measure(image, 2, 14, calibration)
        self.assertEqual([len(x["floors"]) for x in measured["lots"]], [2, 3])
        np.testing.assert_allclose(
            measured["lots"][0]["floors"][0][0], [2.1, 5, 1, 1.6], atol=1 / 50 + 1e-8
        )
        proposal, changes = fit.consistent(measured)
        self.assertEqual(len(changes), 10)
        self.assertFalse(any(c["review"] for c in changes))
        self.assertEqual(proposal, measured)
        measured["lots"][0]["floors"][0].pop()
        with self.assertRaisesRegex(ValueError, "needs review"):
            fit.consistent(measured)

    def test_complementary_coverage_and_provenance(self):
        image, _ = drawn()
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            views = []
            for j, (lo, hi) in enumerate([(0, 275), (470, 739)]):
                frame = image.copy()
                frame[:, lo : hi + 1] = 12
                cv2.imwrite(str(folder / f"v{j}.png"), frame)
                views.append(
                    dict(
                        file=f"v{j}.png",
                        exclude=[[[lo, 0], [hi, 0], [hi, 739], [lo, 739]]],
                        pairs=[
                            [20, 20, 0, 14],
                            [720, 20, 14, 14],
                            [20, 720, 0, 0],
                            [720, 720, 14, 0],
                        ],
                    )
                )
            config = dict(
                views=views,
                length=14,
                height=14,
                band=3.6,
                ppm=50,
                cuts_m=[0, 7, 14],
                count=2,
                detector="glass",
            )
            source = folder / "calibration.json"
            source.write_text(json.dumps(config))
            report = rectify.rectify(source, folder)
            self.assertEqual(
                report["source_sha256"], sha256_file(folder / "rectified.png")
            )
            np.testing.assert_allclose(
                report["lots"][1]["floors"][2][1], [4.9, 11, 1, 1.6], atol=1 / 50 + 1e-8
            )
            coverage = load(folder / "rectification.json")
            self.assertAlmostEqual(coverage["covered_fraction"], 1)
            self.assertLess(coverage["repeated_fraction"], 0.4)
            self.assertGreater(coverage["repeated_fraction"], 0.1)
            marks = folder / "fix.json"
            marks.write_text(json.dumps(dict(source_sha256="changed")))
            with self.assertRaisesRegex(ValueError, "another source"):
                amend.corrected(
                    folder / "measurements.json",
                    folder / "rectified.png",
                    marks,
                    folder / "corrected",
                )

    def test_per_window_matches_claim_targets_once(self):
        truth = np.array([[0, 0, 2, 2], [4, 2, 6, 6]], np.float32)
        candidates = np.array(
            [[0, 0, 2, 2, 0.4], [0, 0, 2, 2, 0.8], [4, 2, 6, 4, 0.9]], np.float32
        )
        self.assertEqual(matches(candidates, truth), [(2, 1, 0.5), (1, 0, 1.0)])
        self.assertEqual(
            metrics([dict(matched=2, predictions=3, windows=2, shop=True)])[
                "complete_images"
            ],
            0,
        )
        self.assertEqual(
            [
                sum(split(i) == s for i in range(1, 379))
                for s in ("train", "development", "test")
            ],
            [277, 26, 75],
        )


class StreetIntegration(unittest.TestCase):
    def test_reload_both_tiers_and_promote_one_lot(self):
        with tempfile.TemporaryDirectory() as name:
            d = Path(name)
            layout, style = recipe.recipe(0, count=1, frontage=7.25)
            for path, obj in (("layout.json", layout), ("style.json", style)):
                (d / path).write_text(json.dumps(obj))
            cmd = [
                sys.executable,
                "thrum.py",
                "street",
                str(d / "layout.json"),
                str(d / "style.json"),
                str(d / "demo"),
                "--full",
                "M01",
                "--tiers",
                "--check",
            ]
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                env={**os.environ, "THRUM_OFFLINE": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=240,
            )
            self.assertEqual(result.returncode, 0, result.stdout[-3400:])
            out = d / "demo"
            checks = out / "checks"
            self.assertTrue(load(checks / "M01/audit.json")["passed"])
            for p in [checks / "batch", checks / "M01/promotion"]:
                lock = load(p / "locks.json")
                self.assertTrue(lock["bit_exact"])
                self.assertGreater(lock["control_changed"], 0)
            ext = out / "exteriors"
            for stem in ("block", "far", "street"):
                self.assertEqual(
                    load(ext / (stem + ".json"))["glb_sha256"],
                    sha256_file(ext / (stem + ".glb")),
                )
            self.assertLess(
                load(ext / "far.json")["triangles"],
                load(ext / "block.json")["triangles"],
            )
            self.assertTrue(
                all(v["passed"] for v in load(checks / "imports.json").values())
            )
