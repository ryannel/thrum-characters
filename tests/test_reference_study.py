"""Small public checks for Phase 2. Never contact an image service."""

import importlib.util
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proof/82-references"))

# Use an isolated module name for the study's capture entry point.


def local(name):
    spec = importlib.util.spec_from_file_location(
        "reference_" + name, ROOT / f"proof/82-references/{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bank = local("bank")
fields = local("fields")
capture = local("capture")
diagnostics = local("measure")


class ReferenceTest(unittest.TestCase):
    def test_map_axis_requires_agreement(self):
        y, x = np.mgrid[-100:101, -100:101] / 90
        z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
        normal = np.uint8(np.stack([x, -y, z], axis=2) * 100 + 127.5)
        depth = np.uint8(np.dstack([z, z, z]) * 196)
        rgb = np.where((z > 0)[:, :, None], [110, 93, 78], [255, 255, 255]).astype(
            "uint8"
        )
        normal[z == 0] = 0
        row = fields.metrics(rgb, depth, normal)
        flip = fields.orientation({"front": row})
        self.assertEqual(flip, dict(x="invert", y="keep"))
        corrected = fields.correct(normal, flip)
        np.testing.assert_array_equal(corrected[z == 0], 0)
        fixed = fields.metrics(rgb, depth, corrected)
        self.assertEqual(fields.orientation({"front": fixed}), dict(x="keep", y="keep"))
        self.assertEqual(
            fields.orientation({"front": fixed, "rear": row})["x"], "unknown"
        )
        with self.assertRaises(ValueError):
            fields.correct(normal, {"x": "unknown", "y": "keep"})

    def test_blank_is_not_compatible(self):
        with self.assertRaisesRegex(ValueError, "Empty frame"):
            diagnostics.component(np.full((20, 30, 3), 255, np.uint8))
        self.assertEqual(bank.layout("fine")[0], (4, 2))
        self.assertEqual(bank.layout("fine-extremities")[1][-1], "Sole")
        with self.assertRaises(ValueError):
            bank.sources("orla", "../file")

    def test_offline_guard_precedes_provider_and_receipts(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", THRUM_OFFLINE="1"),
            patch.object(capture, "secret", side_effect=AssertionError),
        ):
            folder = Path(tmp) / "first"
            with self.assertRaisesRegex(RuntimeError, "Offline"):
                capture.send(folder, {}, None)
            self.assertFalse(folder.exists())

    def test_changed_approved_image_is_named(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(bank, "BANK", Path(tmp)),
        ):
            p = bank.sources("dev", "fine")["colour"]
            p.parent.mkdir(parents=True)
            spec = {"files": {"colour": bank.digest(b"original")}}
            for data, issue in [(None, "Missing"), (b"changed", "Changed")]:
                if data:
                    p.write_bytes(data)
                with self.assertRaisesRegex(
                    ValueError, issue + ".*/dev/fine/first/image.png"
                ):
                    bank.verify("dev", "fine", spec)
            p.write_bytes(b"original")
            bank.verify("dev", "fine", spec)
