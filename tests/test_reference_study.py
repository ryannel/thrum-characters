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


class RegistrationTest(unittest.TestCase):
    def test_downsampling_same_source_and_different_texture(self):
        texture = local("texture")
        rng = np.random.default_rng(12)
        a = rng.normal(135, 12, (256, 256, 3)).astype("f")
        b = rng.normal(135, 12, (256, 256, 3)).astype("f")
        same = texture.common(a, a)
        self.assertEqual(same["offset"], [0, 0])
        self.assertAlmostEqual(same["fine"], 1.0, places=5)
        self.assertLess(abs(texture.common(a, b)["fine"]), 0.1)
        self.assertGreater(texture.common(a, texture.control(a, 145))["fine"], 0.1)

    def test_foot_cut_can_corrupt_the_direction_test(self):
        mask = np.zeros((280, 240), bool)
        mask[30:230, 30:210] = True
        a = np.zeros((*mask.shape, 3), "uint8")
        a[mask] = [128, 128, 255]
        a[30:46, 30:210, 1] = 0
        a[215:230, 30:210, 1] = 0
        colour = np.where(mask[:, :, None], 110, 255).astype("uint8").repeat(3, 2)
        depth = mask.astype("uint8")[:, :, None].repeat(3, 2) * 120
        cut = fields.metrics(colour, depth, a, cut=True)
        uncut = fields.metrics(colour, depth, a)
        self.assertLess(uncut["y"]["edge"][0], 0.6)
        self.assertGreater(cut["y"]["edge"][0], 0.95)

    def test_input_and_output_roles_cannot_cross(self):
        self.assertEqual(bank.layout("localmaps"), bank.layout("local"))
        self.assertEqual(bank.layout("multi-detail"), bank.layout("fine-detail"))
        self.assertEqual(bank.PARENTS["zonemaps"], "zones")
        with self.assertRaises(ValueError):
            capture.plan("orla", "zonemaps")
        with self.assertRaises(ValueError):
            capture.plan("orla", "scaled-normal")


class CoverageTest(unittest.TestCase):
    def test_mask_revision_keeps_shared_and_added_separate(self):
        revision = local("revision")
        mask = np.ones((3, 4), bool)
        a = np.full((3, 4, 3), [164, 91, 62], dtype="uint8")
        b = a.copy()
        a[0, :2] = [12, 75, 170]
        b[0, 1:] = [12, 75, 170]
        stats = revision.paired(a, b, mask, mask)
        self.assertAlmostEqual(stats["added"], 1 / 12, 4)
        self.assertAlmostEqual(stats["lost"], 2 / 12, 4)
        self.assertAlmostEqual(stats["combined"], 11 / 12, 4)
        self.assertEqual(stats["sharedError"], 0)
        with self.assertRaises(ValueError):
            revision.paired(a, b[:1], mask, mask)

    def test_colour_window_never_counts_background(self):
        coverage = local("coverage_study")
        m = np.ones((1000, 300), bool)
        m[230:300, 130:170] = False
        w = coverage.windows(m, m, [0, 0, 300, 1000])
        self.assertIsNone(w["neckline"])
        self.assertEqual(w["hipSides"], 1)

    def test_matching_edit_and_measurement_parents(self):
        from PIL import Image
        import io

        out = io.BytesIO()
        Image.new("RGB", (4, 3), "blue").save(out, format="PNG")

        def fake(name, role):
            return role, out.getvalue(), dict(image_size="8K")

        with patch.object(capture, "parent", fake):
            self.assertEqual(capture.plan("orla", "recut")[0]["parent"], "zones")
            self.assertEqual(
                capture.plan("orla", "contourmaps-normal")[0]["parent"], "contour"
            )
            self.assertEqual(
                capture.plan("orla", "contour-detail-depth")[0]["prompt"],
                capture.PART_DEPTH,
            )


class SlopeTest(unittest.TestCase):
    def test_plane_with_step_has_no_slope_across_occlusion(self):
        slopes = local("slopes")
        y, x = np.indices((50, 64))
        z = (0.15 * x - 0.3 * y) / 1000 + (x >= 30) * 0.22
        v = (x > 1) & (y > 1)
        n, bad = slopes.estimate(z, v, 1000, 6)
        want = np.array([-0.15, -0.3, 1])
        want = want / np.linalg.norm(want)
        np.testing.assert_allclose(n[15, 29], want, atol=0.0002)
        np.testing.assert_allclose(n[15, 30], want, atol=0.0002)
        self.assertTrue(bad[15, 29])
        self.assertFalse(bad[15, 17])
        encoded = slopes.encode(n, v)
        np.testing.assert_array_equal(encoded[0, 0], 0)
        self.assertGreater(encoded[10, 12, 0], 127)
        self.assertLess(encoded[10, 12, 1], 128)
