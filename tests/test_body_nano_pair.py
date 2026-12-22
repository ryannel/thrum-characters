"""The one-sheet control stays one-shot and its fields stay on their native rays."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_nano_pair as nano
    import h3_nano_pair_maps as maps
    import h3_nano_pair_control as control


class NanoRequest(unittest.TestCase):
    def test_offline_never_reaches_a_request(self):
        with patch.dict(nano.os.environ, THRUM_OFFLINE="1"), patch.object(nano, "plan") as prepare:
            with self.assertRaisesRegex(RuntimeError, "Offline"):
                nano.submit("any")
            prepare.assert_not_called()

    def test_wrong_subject_or_pin_stops_before_the_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trial"
            fence = root / "limit-to"
            fence.write_bytes(b"arun")
            with (patch.dict(nano.os.environ, THRUM_OFFLINE="0"),
                  patch.object(nano.capture, "BANK", root), patch.object(nano, "BANK", path),
                  patch.object(nano, "plan", return_value=("current", {}, b"jpeg")),
                  patch.object(nano.capture, "send") as send):
                for pin in ("stale", "current"):
                    with self.assertRaises(ValueError):
                        nano.submit(pin)
                self.assertFalse(path.exists())
                self.assertEqual(fence.read_bytes(), b"arun")
                send.assert_not_called()

    def test_refusal_archived_without_retry_or_leaving_scope_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "trial"
            fence = root / "limit-to"
            fence.write_bytes(b"paused\n")

            def refuse(dest, row, data):
                self.assertEqual(fence.read_bytes(), b"orla")
                self.assertEqual(data, b"jpeg")
                dest.mkdir()
                (dest / "submission.json").write_text(json.dumps(row))
                (dest / "outcome.json").write_text('{"http":400,"status":"failed","seconds":0.2}')
                raise RuntimeError("HTTP 400")

            with (patch.dict(nano.os.environ, THRUM_OFFLINE="0"),
                  patch.object(nano.capture, "BANK", root), patch.object(nano, "BANK", path),
                  patch.object(nano, "plan", return_value=("pin", {"calls": 1}, b"jpeg")),
                  patch.object(nano.capture, "send", side_effect=refuse) as send):
                with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                    nano.submit("pin")
                self.assertEqual(fence.read_bytes(), b"paused\n")
                with self.assertRaises(FileExistsError):
                    nano.submit("pin")
                self.assertEqual(nano.results()["http"], 400)
                self.assertIsNone(nano.results()["estimateUSD"])
                (path / "reference.bin").write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    nano.results()
                send.assert_called_once()

    def test_receipt_and_pixels_are_pinned_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sheet = path / "sheet"
            sheet.mkdir()
            row = dict(model="test")
            for dest in (path / "plan.json", sheet / "submission.json"):
                dest.write_text(json.dumps(row))
            (path / "reference.bin").write_bytes(b"jpeg")
            raw = sheet / "image.png"
            Image.new("RGB", (8, 6), "#777777").save(raw)
            receipt = dict(status="received", model="test", http=200, outputs=1,
                           sha256=nano.capture.sha(raw), size=[8, 6])
            outcome = sheet / "outcome.json"
            outcome.write_text(json.dumps(receipt))
            with (patch.object(nano, "BANK", path), patch.object(nano, "OUTCOME", nano.capture.sha(outcome)),
                  patch.object(nano, "plan", return_value=("pin", row, b"jpeg")) as prepare,
                  patch.object(nano.capture, "send") as send):
                self.assertEqual(nano.results()["size"], [8, 6])
                prepare.assert_called_once_with(transfer=b"jpeg")
                outcome.write_text(json.dumps(dict(receipt, seconds=100)))
                with self.assertRaises(ValueError):
                    nano.results()
                outcome.write_text(json.dumps(receipt))
                raw.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    nano.results()
                send.assert_not_called()

    def test_historical_replay_is_pinned_before_loading_maps_and_uses_no_new_bank(self):
        with (patch.object(nano, "results") as current, patch.object(control, "google_maps") as maps,
              patch.object(control.old, "results", return_value=dict(source="different"))):
            with self.assertRaisesRegex(ValueError, "archived"):
                control.historical()
            current.assert_not_called()
            maps.assert_not_called()


class NanoFields(unittest.TestCase):
    def test_exact_centre_split_and_no_warp(self):
        sheet = np.arange(6*8*3, dtype=np.uint8).reshape(6, 8, 3)
        depth, normal = maps.split(sheet)
        self.assertTrue(np.shares_memory(sheet, normal))
        np.testing.assert_array_equal(depth, sheet[:, :4])
        np.testing.assert_array_equal(normal, sheet[:, 4:])
        for invalid in (sheet[:, :-1], sheet[:, :-2], sheet[:, :, 0], sheet.astype("f")):
            with self.assertRaises(ValueError):
                maps.split(invalid)

    def test_lengths_precede_normalization_and_axis_errors_are_visible(self):
        n = np.array([[0, 0, 1], [1, 1, 1], [0, 0, -.99]])
        self.assertEqual(maps.lengths(n), dict(count=3, median=1., outside10=1, away=1))
        with self.assertRaises(ValueError):
            maps.directions(np.zeros_like(n), n)
        a = np.zeros((12, 14), bool)
        a[3:9, 3:10] = True
        b = np.roll(a, 1, 1)
        result = maps.overlap(a, b)
        self.assertEqual((result["missing"], result["outside"], result["iou"]), (6, 6, .75))
        with self.assertRaises(ValueError):
            maps.overlap(a, b[:, :-1])

    def test_near_positive_camera_signs_and_triangle_checkerboard(self):
        y, x = np.indices((21, 21))
        z = (x*.2 - y*.3)/700.
        rows, cols = np.nonzero(maps.interior(np.ones_like(z, bool), 3))
        expected = np.array([-.2, -.3, 1])/np.sqrt(1.13)
        n = np.broadcast_to(expected, (len(rows), 3))
        for r in (1, 3):
            np.testing.assert_allclose(maps.slopes(z, rows, cols, 700., r), n, atol=1e-10)
        np.testing.assert_allclose(maps.slopes(z, rows, cols, 700., triangle=True), n, atol=1e-10)
        noisy = maps.agreement(z + .0005*(-1.)**(x+y), rows, cols, n, 700., 3)
        self.assertLess(noisy["centred"]["median"], .001)
        self.assertGreater(noisy["triangle"]["median"], 30.)
        with self.assertRaises(ValueError):
            maps.slopes(z, rows, cols, 700., 4)

    def test_common_grid_uses_photo_height_and_omits_incomplete_support(self):
        rgb = np.full((2046, 1364, 3), 225, dtype=np.uint8)
        rgb[200:1800, 300:1000] = [230, 160, 145]
        for y, x in [(500, 400), (500, 800), (1100, 600)]:
            rgb[y:y+100, x:x+100] = [50, 80, 175]
        y, x = np.indices((1023, 682))
        scale = 1599 / (2 * 1.71)
        z = (x*.2 - y*.3)/scale
        n = np.broadcast_to(np.array([-.2, -.3, 1])/np.sqrt(1.13), (*z.shape, 3))
        valid = np.ones_like(z, bool)
        valid[380:400, 290:315] = False
        z[~valid] = np.nan
        result = maps.common_grid(z, n, valid, rgb)
        self.assertEqual(result["pxPerM"], round(scale, 3))
        self.assertGreater(result["clear"]["excluded"], 500)
        for region in ("coverage", "clear"):
            self.assertLess(result[region]["centred"]["median"], .001)
        with self.assertRaises(ValueError):
            maps.common_grid(z, n, np.ones_like(valid), rgb)

    def test_map_links_compensate_for_the_photo_grid(self):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(maps.links(maps.REVIEW, 4672/5632)["slopes"]).query)
        self.assertEqual(q["l"], ["slope"])
        self.assertEqual(q["r"], ["normal"])
        self.assertEqual(q["native"], ["1"])
        for name in ("z", "Z"):
            self.assertAlmostEqual(float(q[name][0])*5632, 4672)
