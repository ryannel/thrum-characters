"""Public offline checks. The provider sheets are private and never required."""

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thrum_pipeline.buildings.capture import capture
from thrum_pipeline.buildings.design import validate
from thrum_pipeline.buildings.joinery import BACK_Y, EDGE_SETBACK, HINGE_Y, leaf_span
from thrum_pipeline.buildings.section import Assembly, SIDES, area, outline
from thrum_pipeline.buildings.surfaces import texture
from thrum_pipeline.buildings.survey import measure
from thrum_pipeline.receipts import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def recipe(name):
    return json.loads((ROOT / "examples" / "buildings" / f"{name}.json").read_text())


class BuildingTests(unittest.TestCase):
    def test_examples_are_well_formed(self):
        for name in ("loft", "kiln"):
            d = recipe(name)
            validate(d)
            plan = Assembly(d)
            for i, side in enumerate(SIDES):
                plan.side = side
                center = np.array(plan.world(0, 0, 0))
                step_x = np.subtract(plan.world(1, 0, 0), center)
                step_y = np.subtract(plan.world(0, 1, 0), center)
                self.assertLess(float(center @ step_y), 0)
                np.testing.assert_array_equal(np.cross(step_x, step_y), [0, 0, 1])
                for a in plan.spec["walls"][side]:
                    points = outline(a)
                    self.assertGreater(area(points), 0)
                    self.assertAlmostEqual(
                        max(z for x, z in points), a["sill"] + a["height"]
                    )
                    self.assertAlmostEqual(
                        max(x for x, z in points) - min(x for x, z in points),
                        a["width"],
                    )

    def test_input_guards(self):
        for field, value in (("depth", 0), ("rise", float("nan")), ("width", False)):
            with self.assertRaises(ValueError):
                validate({**recipe("loft"), field: value})
        d = recipe("kiln")
        d["walls"]["front"][1]["sill"] = 2.5
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate(d)
        d = recipe("kiln")
        d["walls"]["rear"] = [dict(d["walls"]["right"][0], center=0)]
        with self.assertRaisesRegex(ValueError, "chimney"):
            validate(d)

    def test_double_leaf_swept_radius(self):
        for mm in range(1650, 4001):
            width = mm / 1000
            radius = math.hypot(leaf_span(width), BACK_Y - HINGE_Y)
            self.assertLessEqual(radius, width / 2 - EDGE_SETBACK - 0.001 + 1e-12)

    def test_openings_from_independently_drawn_facade(self):
        image = np.full((540, 820, 3), 255, np.uint8)
        cv2.rectangle(image, (60, 80), (759, 479), (55, 91, 157), -1)
        cv2.rectangle(image, (320, 190), (499, 459), (40, 53, 22), -1)
        for x in (185, 635):
            cv2.circle(image, (x, 210), 40, (22, 22, 22), -1)
            cv2.rectangle(image, (x - 40, 210), (x + 40, 360), (22, 22, 22), -1)
        obs = measure(image, 7)
        self.assertEqual(obs["bounds"], [60, 760, 480])
        self.assertEqual(
            [o["kind"] for o in obs["openings"]], ["window", "door", "window"]
        )
        self.assertAlmostEqual(obs["openings"][1]["width"], 1.8)
        with self.assertRaises(ValueError):
            measure(np.ones_like(image) * 255, 7)

    def test_stale_capture_and_offline_miss(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, THRUM_OFFLINE="1"),
        ):
            out = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                capture(out, ["concept"])
            with self.assertRaisesRegex(RuntimeError, "THRUM_OFFLINE"):
                capture(out, ["concept"], online=True)
            image = out / "concept.png"
            image.write_bytes(b"fixture")
            (out / "concept.json").write_text(
                json.dumps(dict(sha256=sha256_file(image), prompt="old"))
            )
            with self.assertRaisesRegex(ValueError, "changed"):
                capture(out, ["concept"], online=True)

    def test_material_tiles_are_deterministic(self):
        for kind in ("stone", "brick", "wood", "slate"):
            color, normal = texture(kind, 64)
            self.assertEqual(color.shape, (64, 64, 3))
            self.assertGreater(color.std(), 2)
            np.testing.assert_array_equal(normal, texture(kind, 64)[1])
            length = np.linalg.norm(normal / 127.5 - 1, axis=-1)
            self.assertLess(float(np.max(abs(length - 1))), 0.008)

    def test_side_alignment_on_known_translation(self):
        from thrum_pipeline.buildings.bays import match

        s = Assembly(recipe("loft"))
        wall = np.full((380, 800, 3), (30, 70, 160), np.uint8)
        # One shared translation of both rectangular openings, in centimetres.
        for x in (215, 585):
            cv2.rectangle(
                wall, (x - 92 + 21, 62 + 15), (x + 92 + 21, 258 + 15), (24, 24, 24), -1
            )
        shift, before, after = match(s, wall)
        np.testing.assert_allclose(shift, [0.21, -0.15], atol=0.01)
        self.assertGreater(after, before)

    def test_roundtrip_offline(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            subprocess.run(
                [
                    sys.executable,
                    "thrum.py",
                    "building",
                    "examples/buildings/kiln.json",
                    str(out),
                    "--lod",
                    "--check",
                ],
                cwd=ROOT,
                env={**os.environ, "THRUM_OFFLINE": "1"},
                check=True,
                capture_output=True,
                timeout=180,
            )
            self.assertTrue((out / "master.blend").is_file())
            self.assertTrue(json.loads((out / "locks.json").read_text())["passed"])
            counts = []
            for package in (out, out / "lod1"):
                data = json.loads((package / "building.json").read_text())
                audit = json.loads((package / "audit.json").read_text())
                self.assertEqual(
                    data["glb_sha256"], sha256_file(package / "building.glb")
                )
                self.assertEqual(data["glb_sha256"], audit["glb_sha256"])
                self.assertTrue(audit["passed"])
                self.assertEqual(audit["swing_samples"], 91)
                self.assertEqual(len(audit["openings"]), 7)
                self.assertEqual(len(data["doors"]), 2)
                counts.append(data["triangles"])
            self.assertLess(counts[1], counts[0])
