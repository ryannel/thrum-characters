"""The fixed-grid skin preparation and its receipt must survive a replay."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from turnaround import skin_pass
from turnaround import capture as transport
from banana import sha


def run_book():
    import importlib.util

    path = ROOT / "proof/80-surface/atlas.py"
    module = importlib.util.module_from_spec(
        spec := importlib.util.spec_from_file_location("atlas80", path)
    )
    with patch.object(
        sys, "path", [str(path.parent), str(path.parent.parent / "78-depth"), *sys.path]
    ):
        spec.loader.exec_module(module)
    return module


class SkinAtlasTests(unittest.TestCase):
    def test_scale_is_defaulted_once_without_editing_a_legacy_recipe(self):
        from turnaround import scaled_recipe

        source = {"age": 0.6}
        self.assertEqual(scaled_recipe(source), {"age": 0.6, "pupilSpanMm": 62.5})
        self.assertNotIn("pupilSpanMm", source)
        measured = dict(source, pupilSpanMm=61.3)
        self.assertEqual(scaled_recipe(measured), measured)

    def test_accounting_is_independent_of_other_studies(self):
        other = object()
        with patch.dict(sys.modules, {"capture": other}):
            atlas = run_book()
            self.assertIs(sys.modules["capture"], other)
            self.assertIsNone(atlas.charge(None))
            self.assertEqual(atlas.charge({"totalTokenCount": 20, "promptTokenCount": 10}), 0.00009)

    def test_constant_clean_skin_and_empty_background_stay_put(self):
        for tone in ([255, 255, 255], [210, 160, 130], [123, 79, 56]):
            a = np.empty((128, 128, 3), np.uint8)
            a[:] = tone
            result, doc = skin_pass.process(a, None)
            np.testing.assert_array_equal(result, a)
            self.assertEqual(doc["changed"], 0)

    def test_thin_lines_are_removed_on_both_sides_of_the_eyelid(self):
        # A horizontal rim crossed by fibres of both orientations.
        a = np.full((140, 160, 3), [194, 140, 105], dtype="uint8")
        a[69:, :] = [235, 228, 214]
        a[65:69, :] = [109, 74, 56]
        for x in range(20, 141, 7):
            a[52:93, x] = 30
        region = np.ones(a.shape[:2], "f")
        out = skin_pass.fibre_pass(a, region, np.zeros_like(region), 180, region)
        for y in (58, 82):
            self.assertLess(float(out[y, 30:126, 1].std()), a[y, 30:126, 1].std() * 0.25)
        self.assertGreater(float(out[80, :, 1].mean() - out[58, :, 1].mean()), 55)

    def test_processing_keeps_fixed_coordinate_grid_and_does_not_mutate_source(self):
        rgb = np.full((300, 244, 3), 255, "uint8")
        cv2.ellipse(rgb, (120, 150), (80, 125), 0, 0, 360, (160, 112, 86), -1)
        one = rgb.copy()
        for x in range(110, 146, 3):
            rgb[95:109, x] = 14
        ref = rgb.copy()
        a, log = skin_pass.process(rgb, None)
        b, other = skin_pass.process(rgb, None)
        self.assertGreater(log["changed"], 0)
        np.testing.assert_array_equal(ref, rgb)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a.min(2) < 215, one.min(2) < 215)
        self.assertEqual(log, other)

    def test_capture_blocker_follows_review_and_file(self):
        tool = run_book()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "sheet.jpg"
            p.write_bytes(b"original")
            review = root / "skin-decisions.json"
            record = dict(
                result="replace", sheet=sha(p), blocked=[], subject="demo", attempt="137-clean"
            )

            def gate():
                tool.confirm_skin("demo", 137, "review", "clean", p)

            with patch.object(tool, "HERE", root):
                with self.assertRaises(ValueError):
                    gate()
                review.write_text(json.dumps({"review": record}))
                with self.assertRaises(ValueError):
                    gate()
                record["result"] = "retain"
                review.write_text(json.dumps({"review": record}))
                gate()
                p.write_bytes(b"other")
                with self.assertRaises(ValueError):
                    gate()

    def test_only_a_definite_rejection_can_be_archived_for_a_new_request(self):
        tool = run_book()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "sheet.jpg"
            p.write_bytes(b"pixels")
            submission = dict(
                inputs={p.name: sha(p)},
                approvedReview="k",
                model=transport.MODEL,
                prompt=transport.prompt("normal"),
                config=transport.FORMAT,
            )
            receipt = dict(role="normal", source=sha(p), status="failed")
            (root / "normal-submission.json").write_text(json.dumps(submission))

            def retry():
                (root / "normal-outcome.json").write_text(json.dumps(receipt))
                tool.archive_rejection(root, "normal", p, "k")

            with self.assertRaises(ValueError):
                retry()
            receipt["http"] = 400
            retry()
            self.assertTrue((root / "rejected/normal-submission.json").exists())
            (root / "normal-submission.json").write_text(json.dumps(submission))
            with self.assertRaises(ValueError):
                retry()
