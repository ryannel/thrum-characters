"""Small public checks for Phase 2. Never contact an image service."""

import importlib.util
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "proof/82-references"


# Other studies use the same local import names, notably capture and ledger.
# Isolate this study and preserve unrelated imports and environment settings.
def local(name):
    names = {f.stem for f in STUDY.glob("*.py")}
    prior = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    try:
        with patch.object(sys, "path", [str(STUDY), *sys.path]), patch.dict(os.environ):
            spec = importlib.util.spec_from_file_location(
                "reference_" + name, STUDY / (name + ".py")
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    finally:
        for k in names:
            sys.modules.pop(k, None)
        sys.modules.update(prior)


bank = local("bank")
fields = local("fields")
capture = local("capture")
diagnostics = local("measure")


class DesignTest(unittest.TestCase):
    def test_head_sheet_follows_verified_sourcing_of_signed_body(self):
        trial = local("face_sheet")
        brief = bank.read(STUDY / "looks/orla-portrait-extreme.json")
        with (tempfile.TemporaryDirectory() as tmp, patch.object(trial.capture,"ROOT",Path(tmp)),
              patch.object(trial.capture,"BANK",Path(tmp)),patch.object(trial,"approved") as read_design):
            root = Path(tmp)
            path = root / "sources/orla/concept.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"selected portrait")
            brief.update(face_reference=bank.filehash(path))
            design = root/"body.json"
            design.write_text(trial.json.dumps(brief))
            panel = root/"extreme/image.png"
            panel.parent.mkdir()
            signed,_ = trial.sheet.prepare(brief,"extreme")
            receipt = panel.with_name("submission.json")
            receipt.write_text(trial.json.dumps(signed))
            read_design.return_value = (dict(layout="four-view",path="extreme/image.png",sha256="b"*64),b"body")
            proposed,original = trial.prepare(design,"head")
            self.assertEqual(original,path.read_bytes())
            for k in ("input","parent","model","seed","thinking"):
                self.assertEqual(proposed[k],signed[k])
            self.assertEqual(proposed["config"]["image_size"],"4K")
            self.assertEqual((proposed["calls"],proposed["retries"]),(1,0))
            self.assertEqual(proposed["role"],"face-sheet")
            self.assertIn(brief["identity"], proposed["prompt"])
            self.assertNotIn(brief["build"], proposed["prompt"])
            receipt.write_text(trial.json.dumps(dict(signed,seed=12)))
            with self.assertRaisesRegex(ValueError,"signed design"):
                trial.prepare(design,"head")

    def test_head_submission_preserves_fence_and_does_not_repeat(self):
        trial = local("face_sheet")
        image = b"selected portrait"
        data = dict(subject="orla",input=trial.capture.digest(image))
        pin = trial.capture.digest(trial.json.dumps(data,sort_keys=True).encode())
        with (tempfile.TemporaryDirectory() as tmp,patch.object(trial.capture,"BANK",Path(tmp)),
              patch.dict(os.environ,THRUM_OFFLINE=""),patch.object(trial.capture,"send") as network):
            out,fence = Path(tmp)/"new",Path(tmp)/"limit-to"
            fence.write_bytes(b"paused\n")
            network.side_effect=RuntimeError("test interruption")
            with self.assertRaisesRegex(RuntimeError,"interruption"):
                trial.submit(out,data,image,pin)
            self.assertEqual(fence.read_bytes(),b"paused\n")
            out.mkdir()
            with self.assertRaises(ValueError):
                trial.submit(out,data,image,pin)
            network.assert_called_once()

    def test_portrait_to_sheet_uses_only_the_requested_original(self):
        sheet = local("character_sheet")
        brief = bank.read(STUDY / "looks/orla-portrait-full.json")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sheet.capture, "ROOT", Path(tmp)):
            path = Path(tmp) / "sources/orla/concept.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"selected portrait")
            brief["face_reference"] = bank.filehash(path)
            request, attachment = sheet.prepare(brief, "portrait-full")
            self.assertEqual(attachment, path.read_bytes())
            self.assertEqual(request["input"], brief["face_reference"])
            self.assertEqual(request["parent"], brief["face_reference"])
            self.assertEqual(request["seed"], 12345)
            self.assertEqual(request["config"]["image_size"], "2K")
            with self.assertRaises(ValueError):
                sheet.prepare(dict(brief, source={}), "mixed")
            path.write_bytes(b"wrong portrait")
            with self.assertRaisesRegex(ValueError, "exact portrait"):
                sheet.prepare(brief, "portrait-full")

    def test_seed_trial_repeats_identical_payload_then_changes_one_phrase(self):
        trial = local("seed_trial")
        rows = trial.plans()
        self.assertEqual(len({r["attempt"] for r in rows}), 3)
        sender = trial.capture
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sender, "BANK", Path(tmp)),
            patch.object(sender, "secret", return_value="mock"),
            patch.dict(os.environ, THRUM_OFFLINE="0"),
            patch.object(sender.requests, "post") as post,
            patch("builtins.print"),
        ):
            post.return_value.status_code = 400
            post.return_value.content = b"offline mock"
            for entry in rows:
                with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                    sender.send(trial.slot(entry), entry, None)
            a, b, c = [call.kwargs["json"] for call in post.call_args_list]
        self.assertEqual(a, b)
        self.assertEqual(a["generation_config"]["seed"], 12345)
        self.assertEqual(a["response_format"]["image_size"], "2K")
        self.assertEqual([x["type"] for x in a["input"]], ["text"])
        self.assertEqual(c["input"][0]["text"].count(trial.CHANGE), 1)
        c["input"][0]["text"] = c["input"][0]["text"].replace(trial.CHANGE, "")
        self.assertEqual(a, c)

    def test_seed_follows_character_across_text_tweaks_and_image_edits(self):
        sheet = local("character_sheet")
        brief = bank.read(STUDY / "looks/orla-4.json")
        first, _ = sheet.prepare(brief, "original")
        tweak, _ = sheet.prepare(dict(brief, wardrobe="Blue tank."), "new")
        self.assertNotEqual(first["prompt"], tweak["prompt"])
        self.assertEqual(first["seed"], 12345)
        self.assertEqual(tweak["seed"], first["seed"])
        self.assertEqual(set(sheet.SEEDS), set(capture.DEV))
        self.assertEqual(len(set(sheet.SEEDS.values())), len(capture.DEV))
        with self.assertRaisesRegex(ValueError, "Seeds"):
            sheet.prepare(dict(brief, seed=12346), "new")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sheet.capture, "BANK", Path(tmp)):
            path = Path(tmp) / "inputs/orla/character-sheet/original/image.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"selected sheet")
            source = dict(role="character-sheet", attempt="original", sha256=bank.filehash(path))
            edit = dict(subject="orla", edit="Change only tank colour", source=source)
            receipt = path.with_name("submission.json")
            receipt.write_bytes(bank.encode(first))
            revision, _ = sheet.prepare(edit, "revision")
            self.assertEqual(revision["seed"], first["seed"])
            receipt.write_bytes(bank.encode(dict(first, seed=12346)))
            with self.assertRaisesRegex(ValueError, "seed"):
                sheet.prepare(edit, "revision")

    def test_seed_is_sent_and_recorded_without_a_paid_call(self):
        sheet = local("character_sheet")
        request, image = sheet.prepare(bank.read(STUDY / "looks/orla-4.json"), "new")
        sender = sheet.capture
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sender, "BANK", Path(tmp)),
            patch.object(sender, "secret", return_value="mock"),
            patch.dict(os.environ, THRUM_OFFLINE="0"),
            patch.object(sender.requests, "post") as post,
            patch("builtins.print"),
        ):
            post.return_value.status_code = 400
            post.return_value.content = b"mock unsupported parameter"
            folder = Path(tmp) / "new"
            with self.assertRaisesRegex(RuntimeError, "HTTP 400"):
                sender.send(folder, request, image)
            post.assert_called_once()
            body = post.call_args.kwargs["json"]
            self.assertEqual(body["generation_config"], dict(thinking_level="high", seed=12345))
            self.assertEqual(bank.read(folder / "submission.json"), request)

    def test_only_archived_unseeded_sheets_can_replay_without_seed(self):
        sheet = local("character_sheet")
        request = sheet.plan(bank.read(STUDY / "looks/orla-projection.json"), "projection")
        saved = request.copy()
        saved.pop("seed")
        archived = sheet.UNSEEDED["orla", "projection"]
        self.assertIsNone(sheet.review_seed(request, saved, archived))
        self.assertEqual(sheet.review_seed(request, request, "new"), 12345)
        for invalid in (saved, dict(request, seed=12346)):
            with self.assertRaisesRegex(ValueError, "seed"):
                sheet.review_seed(request, invalid, "new")

    def test_text_sheet_needs_no_portrait_or_front(self):
        sheet = local("character_sheet")
        brief = dict(subject="orla", identity="Copper curls.", build="Adult.",
                     wardrobe="Green tank.", portrait="unread", slot="ignored")
        with patch.object(Path, "read_bytes", side_effect=AssertionError):
            request, attachment = sheet.prepare(brief, "first")
        self.assertIsNone(attachment)
        self.assertIsNone(request["input"])
        self.assertIsNone(request["parent"])
        self.assertNotIn("unread", str(request))
        for key in ("identity", "build", "wardrobe"):
            self.assertIn(brief[key], request["prompt"])
        self.assertEqual((request["calls"], request["retries"]), (1, 0))
        self.assertEqual(request["config"]["image_size"], "4K")
        with self.assertRaises(ValueError):
            sheet.plan(brief, "../first")

    def test_sheet_edit_requires_exact_selected_parent(self):
        sheet = local("character_sheet")
        with tempfile.TemporaryDirectory() as tmp, patch.object(sheet.capture, "BANK", Path(tmp)):
            path = Path(tmp) / "inputs/orla/signed-outfit/first/image.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"selected four views")
            source = dict(role="signed-outfit", attempt="first", sha256=bank.filehash(path))
            brief = dict(subject="orla", edit="Keep all four views", source=source)
            request, attachment = sheet.prepare(brief, "revision")
            self.assertEqual(attachment, path.read_bytes())
            self.assertEqual(request["input"], source["sha256"])
            self.assertEqual(request["parent"], source["sha256"])
            self.assertEqual(request["prompt"], brief["edit"])
            path.write_bytes(b"wrong version")
            with self.assertRaisesRegex(ValueError, "exact source"):
                sheet.prepare(brief, "revision")
            with self.assertRaises(ValueError):
                sheet.prepare(brief, "../revision")

    def test_signed_sheet_reopens_all_four_panels(self):
        import io
        from PIL import Image
        designs = local("designs")
        raw = io.BytesIO()
        Image.new("RGB", (602, 256)).save(raw, "PNG")
        asset = dict(layout="four-view", sha256=bank.digest(raw.getvalue()))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            sys.modules, bank=bank, character_sheet=local("character_sheet")
        ), patch.object(designs, "approved", return_value=(asset, raw.getvalue())), patch.object(
            bank, "detect", return_value=None
        ):
            _, row, _ = designs.review_image(bank.Cache(Path(tmp), False), "orla")
        self.assertEqual(row["views"], ["Front", "L 45", "Left", "Rear"])
        self.assertEqual([frame["crop"][2] for frame in row["frames"].values()],
                         [150, 301, 452, 602])
        self.assertEqual(row["inputs"]["files"]["colour"], asset["sha256"])

    def test_signed_asset_uses_only_exact_approved_bytes(self):
        import json
        designs = local("designs")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry = root / "designs.json"
            image = root / "whole.png"
            image.write_bytes(b"approved image")
            item = dict(path=image.name, status="signed-off", sha256=bank.filehash(image))
            registry.write_text(json.dumps(dict(assets=dict(
                orla=item, dragon=dict(item, status="cropped"),
                house=dict(item, status="edit-requested")
            ))))
            self.assertEqual(designs.approved("orla", registry, root)[1], image.read_bytes())
            for name in ("dragon", "house", "unknown"):
                with self.assertRaisesRegex(ValueError, "sign-off"):
                    designs.approved(name, registry, root)
            image.write_bytes(b"replacement")
            with self.assertRaisesRegex(ValueError, "Changed design"):
                designs.approved("orla", registry, root)
            image.rename(root / "portrait.png")
            with self.assertRaises(FileNotFoundError):
                designs.approved("orla", registry, root)


class LookTest(unittest.TestCase):
    def test_only_visual_descriptions_and_one_portrait(self):
        look = local("character_look")
        brief = bank.read(STUDY / "orla-look.json")
        with self.assertRaisesRegex(ValueError, "fresh visual brief"):
            look.plan(brief)
        brief.pop("archive")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            look.capture, "ROOT", Path(tmp)
        ):
            path = Path(tmp) / "sources/orla/concept.png"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"portrait")
            brief.update(slot="fieldlook2", portrait=look.capture.digest(b"portrait"))
            data, image = look.plan(brief)
            self.assertEqual(image, b"portrait")
            self.assertEqual(data["config"]["image_size"], "2K")
            self.assertEqual((data["calls"], data["retries"]), (1, 0))
            for key in ("identity", "build", "wardrobe"):
                self.assertIn(brief[key], data["prompt"])
            with self.assertRaises(ValueError):
                look.plan(dict(brief, setting="extra"))
            alternate, original = look.plan(dict(brief, layout="build-first"))
            self.assertEqual(original, image)
            self.assertEqual(alternate["input"], data["input"])
            self.assertLess(alternate["prompt"].index(brief["build"]),
                            alternate["prompt"].index(brief["identity"]))
            with self.assertRaises(ValueError):
                look.plan(dict(brief, layout="invalid"))
            with self.assertRaisesRegex(ValueError, "Portrait changed"):
                look.plan(dict(brief, portrait="changed"))


class CutTest(unittest.TestCase):
    def test_direct_conditioning(self):
        mod = local("direct")
        with patch.object(
            mod.capture, "anchor", return_value=("design", b"heads")
        ) as anchor:
            words, source = mod.plan("orla", "words")
            shell, resin = mod.plan("orla", "mannequin")
            regions, paint = mod.plan("orla", "regions")
            self.assertEqual(
                regions["prompt"], words["prompt"].replace(mod.MATERIAL, mod.REGIONS)
            )
            self.assertIn("outer hip", regions["prompt"])
            circles, extra = mod.plan("orla", "round")
            self.assertEqual(
                circles["prompt"], words["prompt"].replace(mod.MATERIAL, mod.ROUND)
            )
            minimal, guide = mod.plan("orla", "minimal")
            self.assertEqual(
                minimal["prompt"], words["prompt"].replace(mod.MATERIAL, mod.MINIMAL)
            )
            self.assertIn("only intimate areas and nothing else", mod.MINIMAL)
            gap, image = mod.plan("orla", "gap")
            self.assertEqual(
                gap["prompt"].split("Lower mask:")[0],
                circles["prompt"].split("Lower mask:")[0],
            )
            self.assertEqual(
                gap["prompt"].split("Only those specified")[1],
                circles["prompt"].split("Only those specified")[1],
            )
            photo, attachment = mod.plan("orla", "photo")
            self.assertEqual(
                photo["prompt"], words["prompt"].replace(mod.MATERIAL, mod.PHOTO)
            )
            self.assertIn("middle two thirds", photo["prompt"])
            pigment, pixels = mod.plan("orla", "pigment")
            self.assertEqual(
                pigment["prompt"].split("Upper pair:")[1],
                photo["prompt"].split("Upper pair:")[1],
            )
            self.assertIn("matte pigment", pigment["prompt"])
            for plan, data in [
                (pigment, pixels),
                (photo, attachment),
                (gap, image),
                (minimal, guide),
                (words, source),
                (shell, resin),
                (regions, paint),
                (circles, extra),
            ]:
                self.assertIsNone(data)
                self.assertIsNone(plan["input"])
                self.assertIsNone(plan["parent"])
                self.assertEqual((plan["calls"], plan["retries"]), (1, 0))
            anchor.assert_not_called()
            guided, data = mod.plan("orla", "headonly")
            anchor.assert_called_once_with("orla", multi=True)
            self.assertEqual(guided["input"], mod.capture.digest(data))
            self.assertEqual(
                words["prompt"],
                guided["prompt"].replace(mod.capture.IDENTITY + "\n", ""),
            )
            self.assertIn("No bridge", words["prompt"])
            self.assertIn("opaque sculpted resin", shell["prompt"])
            self.assertNotIn(mod.capture.LOOK, shell["prompt"])
            with self.assertRaises(ValueError):
                mod.plan("lev", "words")

    def test_upper_peak_offset_is_signed_and_scale_free(self):
        study = local("direct_test")
        shape = np.zeros((100, 240), bool)
        shape[10:90, 10:90] = True
        shape[10:90, 140:220] = True
        shape[10:15, 140:180] = False
        for scale in [1, 2]:
            self.assertEqual(
                study.upper_peaks(shape.repeat(scale, 0).repeat(scale, 1)), [0, 0.25]
            )
            self.assertEqual(study.upper_peaks(shape[:, ::-1]), [-0.25, 0])

    def test_complement_preserves_first_colours_and_distinguishes_conflicts(self):
        study = local("cut_test")
        original = np.array([0, 1, 1, 2, 3, 4, 4, 4, 4])
        edit = np.array([1, 1, 2, 4, 2, 0, 1, 2, 3])
        np.testing.assert_array_equal(
            study.combine(original, edit), [1, 1, 1, 2, 2, 4, 1, 2, 4]
        )
        np.testing.assert_array_equal(
            study.combine(original, edit, True), [0, 1, 1, 2, 3, 4, 4, 2, 4]
        )
        np.testing.assert_array_equal(original, [0, 1, 1, 2, 3, 4, 4, 4, 4])

    def test_second_sheet_does_not_promote_a_single_angle_to_a_repeat(self):
        study = local("cut_test")
        view = np.arange(5)
        for strict in (True, False):
            np.testing.assert_array_equal(study.combine(view, view, strict), view)


class SwimwearTest(unittest.TestCase):
    def test_only_the_clothing_paragraph_changes(self):
        rev = local("swimmer")
        with patch.object(rev.capture, "anchor", return_value=("design", b"eight")):
            before, guide = rev.generate.planned("arun", "contour")
            clothing = rev.capture.apparel("arun", "contour")
            rev.configure("arun")
            after, same = rev.generate.planned("arun", "contour")
        self.assertIn("chest and pectorals", clothing)
        before["prompt"] = before["prompt"].replace(clothing, rev.BRIEFS)
        self.assertEqual(before, after)
        self.assertEqual(guide, same)
        self.assertIn("Shirtless", after["prompt"])
        self.assertNotIn("upper mask", after["prompt"])
        self.assertEqual(after["forecastUSD"], 0.50)
        self.assertEqual(rev.generate.slot("arun", "contour").parents[3], rev.STORE)
        with self.assertRaises(ValueError):
            rev.configure("orla")

    def test_body_pin_cannot_authorise_fields(self):
        rev = local("swimmer")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(rev, "STORE", Path(temp)),
            patch.object(rev.capture, "anchor", return_value=("design", b"eight")),
            patch.object(rev.generate, "ledger", return_value={"attempts": []}),
            patch.object(rev.capture, "send") as send,
        ):
            body = rev.plan("arun", True)
            full = rev.plan("arun")
            self.assertEqual((body["calls"], body["usd"]), (1, 0.5))
            self.assertEqual((full["calls"], full["usd"]), (6, 1.75))
            self.assertNotEqual(body["selection"], full["selection"])
            with self.assertRaises(ValueError):
                rev.submit("arun", False, body["selection"])
            send.assert_not_called()


class ReferenceTest(unittest.TestCase):
    def test_registration_risk_matches_exhaustive_square_shifts(self):
        study = local("tolerance")
        # A hole, an internal covered pixel and a crop boundary are different
        # reasons for an otherwise good nominal point to become unsafe.
        eligible = np.ones((13, 16), bool)
        eligible[3, 5] = False
        blue = np.zeros_like(eligible)
        blue[9, 12] = True
        eligible[blue] = False
        clearance, blue_distance = study.distances(eligible, blue)
        for r in range(5):
            valid = np.pad(eligible, r)
            covered = np.pad(blue, r)
            windows = np.lib.stride_tricks.sliding_window_view
            shape = (2 * r + 1, 2 * r + 1)
            np.testing.assert_array_equal(
                clearance > r, windows(valid, shape).all((2, 3))
            )
            np.testing.assert_array_equal(
                blue_distance <= r, windows(covered, shape).any((2, 3))
            )
        with self.assertRaises(ValueError):
            study.distances(blue, blue)

    def test_registration_sweep_includes_the_unchanged_approved_baseline(self):
        pack = local("review_pack")
        reports = pack.approved_reports()
        for name, record in reports["cast"]["subjects"].items():
            trial = reports["tolerance"][name]
            self.assertEqual(trial["source"], record["coverage"]["key"])
            self.assertEqual(trial["report"], record["report"])
            reference = record["coverage"]["probes"]["relaxed"]["eight"]
            for value in ("supported", "repeated"):
                self.assertAlmostEqual(
                    trial["regions"]["base"]["body"][value], reference[value], places=4
                )
                for region in trial["regions"]["base"]:
                    series = [s[region][value] for s in trial["regions"].values()]
                    self.assertEqual(series, sorted(series, reverse=True))

    def test_review_pack_rechecks_the_published_pixels_and_source(self):
        pack = local("review_pack")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "tile"
            path.write_bytes(b"diagnostic")
            tile = path.rename(root / (pack.filehash(path) + ".png"))
            entry = dict(
                kind="face", views=["Front"], key="map", title="Cheek", source="head"
            )
            index = {"a": {"skin-facing": entry}}
            row = dict(
                name="a",
                role="skin-facing",
                kind="face",
                views=["Front"],
                patch={"head": "head"},
                frames={"Front": dict(thumb=tile.name, images=dict(fine=tile.name))},
            )
            wanted = {"skin-facing": "map"}
            with (
                patch.object(pack, "REVIEW", root),
                patch.object(pack, "load", return_value=row),
            ):
                self.assertTrue(pack.present(index, "a", wanted, set()))
                entry["source"] = "older"
                self.assertFalse(pack.present(index, "a", wanted, set()))
                entry["source"] = "head"
                tile.write_bytes(b"changed")
                self.assertFalse(pack.present(index, "a", wanted, set()))
                tile.unlink()
                self.assertFalse(pack.present(index, "a", wanted, set()))

    def test_review_pack_keeps_all_seven_decisions_without_experimental_controls(self):
        pack = local("review_pack")
        data = pack.approved_reports()
        self.assertEqual(list(data["cast"]["subjects"]), list(pack.CAST))
        self.assertEqual(set(data["turns"]), {"head", "contour", "guide"})
        self.assertEqual(set(data["openings"]), set(pack.CAST))
        for n, r in data["cast"]["subjects"].items():
            self.assertNotIn("replay", r)
            self.assertEqual(r["coverage"]["key"], data["openings"][n]["key"])
            self.assertEqual(r["report"], data["edges"][n]["report"])
        with self.assertRaisesRegex(ValueError, "turns changed"):
            pack.match("turns", data["turns"], dict(data["turns"], more=True))

    def test_projected_opening_separates_tip_and_omits_background(self):
        study = local("openings")
        box = [0, 0, 100, 100]
        grid = np.full((100, 100), 2)
        grid[27:] = 4
        v = study.measure(grid, box, "v", 31)
        self.assertEqual(v["total"], 60)
        self.assertEqual(v["atTip"], v["blue"])
        self.assertEqual(v["usableTip"], 0)
        self.assertEqual(v["repeated"], v["eligible"])
        hips = study.measure(grid, box, "hip", 44)
        grid[:, 50:] = 6
        one_side = study.measure(grid, box, "hip", 44)
        self.assertGreater(hips["total"], 0)
        self.assertEqual(hips["total"], 2 * one_side["total"])
        grid[:, :] = 5
        self.assertEqual(study.measure(grid, box, "v", 31)["total"], 0)

    def test_open_neck_is_not_a_silhouette_normal(self):
        y, x = np.mgrid[-200:201, -200:201] / 180
        inside = (x * x + y * y < 1) & (y < -0.25)
        z = np.sqrt(np.maximum(0, 1 - x * x - y * y))
        normal = np.uint8(np.stack([-x, -y, z], axis=2) * 110 + 127.5)
        normal[~inside] = 0
        gray = np.uint8(np.dstack([z, z, z]) * 224)
        gray[~inside] = 0
        colour = np.where(inside[:, :, None], [102, 88, 75], [255, 255, 255]).astype(
            "uint8"
        )
        raw = fields.metrics(colour, gray, normal)
        valid = fields.metrics(colour, gray, normal, neck=True)
        self.assertEqual(raw["y"]["slope"], valid["y"]["slope"])
        self.assertLess(raw["y"]["edge"][0], 0.70)
        self.assertEqual(fields.orientation({"test": valid})["y"], "keep")
        normal[inside, 1] = 255 - normal[inside, 1]
        reverse = fields.metrics(colour, gray, normal, neck=True)
        self.assertEqual(fields.orientation({"test": reverse})["y"], "invert")
        self.assertEqual(fields.orientation({"a": valid, "b": reverse})["y"], "unknown")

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


class ContractTest(unittest.TestCase):
    def test_registered_normals_must_face_the_camera_for_export(self):
        views = local("reference_views")
        export_check = local("validate_views")
        grid = (44, 48)
        images = {
            k: np.full((*grid, 3), 140, "uint8")
            for k in ("colour", "depth", "normal", "mask")
        }
        images["normal"][11, 10] = [151, 170, 127]
        images["normal"][12, 10] = [211, 170, 128]
        images["normal"][13, 10] = [0, 0, 0]
        row = dict(
            kind="detail",
            frames={"Palm": dict(box=[0, 0, 48, 44])},
            inputs=dict(axes=dict(x="keep", y="keep")),
        )
        with patch.object(views, "rgb", side_effect=lambda f, k="colour": images[k]):
            data = views.decode(row, "Palm")
        self.assertTrue(data["backFacing"][11, 10])
        self.assertTrue(np.isnan(data["depth"][11, 10]))
        self.assertTrue(data["valid"][12, 10])
        self.assertFalse(data["valid"][13, 10])
        self.assertFalse(data["backFacing"][13, 10])
        self.assertFalse(data["normal"][11, 10].any())
        data.update(angle=np.array("Palm"), report=np.array("digest"))
        args = (
            data,
            "detail",
            dict(name="Palm", crop=[0, 0, 48, 44], normals="predicted"),
            "digest",
        )
        self.assertGreater(export_check.check(*args)["rejected"], 0)
        data["normal"][12, 10, 2] *= -1
        with self.assertRaisesRegex(ValueError, "Back-facing"):
            export_check.check(*args)

    def test_mask_excludes_accessory_region_and_blue_boundaries(self):
        views = local("reference_views")
        col = np.full((1000, 500, 3), [74, 48, 36], dtype="uint8")
        col[235:320, 160:340] = [10, 40, 208]
        col[65:69, 240:249] = [248, 249, 250]
        mask = np.zeros((1000, 500), "uint8")
        mask[:, :400] = 1
        blue, near, eligible = views.material_masks(
            col, mask.astype(bool), [0, 0, 400, 1000]
        )
        self.assertTrue(blue[241, 210])
        self.assertTrue(near[322, 241])
        self.assertFalse(eligible[66, 244])
        self.assertTrue(eligible[335, 244])
        self.assertFalse(eligible[200, 420])
        self.assertFalse((eligible & near).any())

    def test_derived_map_uses_masked_plane(self):
        slopes = local("slopes")
        y, x = np.indices((120, 100))
        z = 0.001 * (0.26 * x + 0.11 * y)
        good = (x > 10) & (x < 90) & (y > 9)
        z[~good] = np.nan
        n, uncertain = slopes.plane(z, good, 1000, 0.006)
        target = np.array([-0.26, 0.11, 1])
        np.testing.assert_allclose(
            n[50, 50], target / np.linalg.norm(target), atol=0.0002
        )
        self.assertFalse(uncertain[50, 50])
        self.assertTrue(uncertain[50, 11])
        self.assertTrue((n[~good] == 0).all())

    def test_changed_parent_invalidates_set_before_generation(self):
        sets = local("sets")
        import copy

        cap, selected = sets.inputs("orla")
        self.assertEqual(len(list(sets.required("orla", selected))), 9)
        altered = copy.deepcopy(cap)
        altered["slots"]["contour-detail"]["parent"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Wrong conditioning"):
            sets.check_bundle(altered, selected)
        selected["contour"]["height"] = 1
        with self.assertRaisesRegex(ValueError, "Differing"):
            sets.check_bundle(cap, selected)

    def test_empty_offline_cache_never_submits(self):
        gen = local("generate")
        with (
            patch.dict("os.environ", THRUM_OFFLINE="1"),
            patch.object(gen, "plan", side_effect=AssertionError),
        ):
            with self.assertRaisesRegex(RuntimeError, "Offline"):
                gen.generate("orla", "untrusted")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gen.capture, "BANK", Path(tmp)),
            patch.object(
                gen, "planned", return_value=({"calls": 1, "parent": "fake"}, None)
            ),
            patch.object(gen, "ledger", return_value={"attempts": []}),
        ):
            planned = gen.plan("orla")
            self.assertEqual(planned["remainingCalls"], 6)
            self.assertEqual(planned["forecastUSD"], 1.75)
            self.assertEqual(planned["retries"], 0)
            self.assertEqual(planned["slots"]["contour-detail"]["state"], "waiting")
            folder = gen.slot("orla", "contour")
            folder.mkdir(parents=True)
            self.assertEqual(gen.plan("orla")["remainingCalls"], 0)

    def test_failed_slots_are_never_resubmitted(self):
        from unittest.mock import Mock

        gen = local("generate")
        counts = {}

        def fake_send(path, expected, attachment):
            role = path.parent.name
            counts[role] = counts.get(role, 0) + 1
            if role == gen.OPTIONAL:
                raise RuntimeError("HTTP 400")

        def fake_status(name, role, expected):
            if role not in counts:
                return dict(state="new")
            if role == gen.OPTIONAL:
                return dict(state="failed", http=400)
            return dict(state="ready", sha256="0" * 64)

        with (
            patch.dict("os.environ", THRUM_OFFLINE="0"),
            patch.object(
                gen, "planned", return_value=({"calls": 1, "parent": "fake"}, None)
            ),
            patch.object(gen, "ledger", return_value={"attempts": []}),
            patch.object(gen, "status", fake_status),
            patch.object(gen.capture, "BANK", Path("/not-an-existing-test-folder")),
            patch.object(gen.capture, "send", Mock(side_effect=fake_send)),
        ):
            pin = gen.plan("orla")["pin"]
            with self.assertRaises(ValueError):
                gen.generate("orla", "stale")
            self.assertEqual(counts, {})
            gen.generate("orla", pin)
            new = gen.plan("orla")
            gen.generate("orla", new["pin"])
            self.assertEqual(new["remainingCalls"], 0)
            self.assertEqual(counts, {r: 1 for r in gen.SLOTS})


class SurfaceCoverageTest(unittest.TestCase):
    def test_triangle_facing_occlusion_and_blue_exclusions(self):
        fp = local("footprint")
        cam = fp.Camera(np.eye(3), 100, [4, 4, 0])
        xyz = np.array(
            [[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0], [-0.10, 0, 0]]
        )
        n = np.tile([0.0, 0.0, 1.0], (5, 1))
        n[2] *= -1
        z = np.zeros((9, 9))
        z[4, 5] = 0.03
        blue = z > 0
        blue[4, 7] = True
        a, b, _ = fp.projected(
            xyz,
            n,
            cam,
            z.shape,
            np.array([9, 9]),
            z,
            ~blue,
            blue,
            np.zeros((9, 9, 3), "uint8"),
        )
        np.testing.assert_array_equal(a, [1, 0, 0, 0, 0])
        np.testing.assert_array_equal(b, [False, False, False, True, False])

    def test_area_weights_are_independent_of_sample_and_camera_count(self):
        fp = local("footprint")
        w = np.array([1.0, 2.0, 4.0, 3.0, 1.0, 9.0])
        ratings = np.array(
            [[1.0, 1.0, 1.0, 0, 0, 1.0], [0, 1.0, 0, 0, 0, 1.0], [0, 0, 0, 0, 0, 0]]
        )
        blue = np.zeros_like(ratings, bool)
        blue[2, [2, 3]] = True
        colours = np.zeros((3, 6, 3), "uint8")
        colours[0, 1] = [90, 140, 130]
        colours[1, 5] = [24, 24, 24]
        result, cls = fp.summaries(w, ratings, blue, colours)
        np.testing.assert_array_equal(cls, [1, 2, 3, 4, 0, 2])
        self.assertAlmostEqual(result["observed"], 0.8)
        self.assertAlmostEqual(result["supported"], 0.6)
        self.assertAlmostEqual(result["repeated"], 0.55)
        self.assertEqual(result["medianRgbGap"], 24)
        self.assertEqual(result["p90RgbGap"], 120)

    def test_analytic_cylinder_cardinal_redundancy(self):
        # A cylinder with no caps. Four level views each cover 140 degrees.
        # Coverage should be complete, with 200 / 360 degrees seen twice.
        fp = local("footprint")
        from types import SimpleNamespace

        count = 360
        theta = np.radians(np.arange(count))
        ring = np.stack(
            [0.2 * np.sin(theta), np.zeros(count), 0.2 * np.cos(theta)], axis=1
        )
        points = np.vstack([ring + [0, y, 0] for y in [-0.15, 0.15]])
        faces = []
        for i in range(count):
            j = (i + 1) % count
            faces.extend([[i, j, i + count], [j, j + count, i + count]])
        surf = SimpleNamespace(xyz=points, faces=np.array(faces))
        views = []
        samples = []
        for angle in range(0, 360, 45):
            t = np.radians(angle)
            cam = fp.Camera(
                [[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]],
                600,
                [150, 150, 0],
            )
            views.append(dict(camera=cam.record(), shape=[301, 301]))
            valid = np.ones((301, 301), bool)
            samples.append((np.zeros((301, 301, 3), "uint8"), valid, ~valid))
        stats, _ = fp.inspect(surf, views, samples, 2)
        self.assertEqual(stats["four"]["supported"], 1)
        self.assertAlmostEqual(stats["four"]["repeated"], 200 / 360, places=3)
        self.assertAlmostEqual(stats["eight"]["repeated"], 1)


class CameraCentreTest(unittest.TestCase):
    def test_head_translation_does_not_fit_arm_errors(self):
        module = local("framing")
        observed = np.zeros((600, 375), bool)
        observed[20:85, 165:209] = True
        observed[85:577, 123:253] = True
        expected = np.roll(observed, -13, axis=1)
        self.assertEqual(module.centre(observed, expected), 13)
        corrected = np.roll(expected, 13, axis=1)
        self.assertEqual(module.score(observed, corrected)["below"], 1.0)
        observed[144:267, 8:151] = True
        self.assertEqual(module.centre(observed, expected), 13)
        self.assertLess(module.score(observed, corrected)["below"], 0.9)


class RegistryTest(unittest.TestCase):
    def test_signed_replay_restores_the_original_candidate_link(self):
        sets = local("sets")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            review = path / "review"
            review.mkdir()
            catalog = review / "catalog.json"
            catalog.write_text('{"dev":{"body":{"key":"p"}}}')
            summary = dict(name="dev", keys=dict(body="p"))
            with patch.object(sets, "BANK", path), patch.object(sets, "REVIEW", review):
                first = sets.attach(summary, "report")
                candidate = review / (first + ".json")
                contents = candidate.read_bytes()
                candidate.unlink()
                approved = sets.attach(summary, "report", {"decision": "usable"})
                self.assertNotEqual(first, approved)
                self.assertEqual(contents, candidate.read_bytes())
                self.assertIsNone(bank.read(candidate)["review"])
                self.assertEqual(bank.read(catalog)["dev"]["body"]["review"], approved)

    def test_projected_grid_uses_matching_anatomical_distances(self):
        grid = local("sampling")
        full = dict(box=[0, 0, 200, 3200], face=dict(pupil=120))
        head = dict(face=dict(pupil=600))
        parts = dict(
            projectedHandMm=150,
            detailWrist=dict(length=1000),
            projectedFootMm=210,
            detailFootPx=1200,
        )
        expected = dict(body=0.5, bodyFields=1.0, head=0.1, hand=0.15, foot=0.175)
        self.assertEqual(grid.projected_size(1.6, full, head, parts), expected)

    def test_slow_publisher_preserves_intervening_reviews_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            catalog = path / "catalog.json"
            sources = path / "sources.json"
            sources.write_text('{"dev":{"body":{},"head":{}}}')

            def slow(name, role, spec):
                if role == "head":
                    with bank.updating(catalog) as latest:
                        latest["dev"] = {
                            "body": {"key": "body", "review": "approved"},
                            "survey": {"key": "other"},
                        }
                return {"views": ["Front"], "kind": "body"}, role, True

            with (
                patch.object(bank, "BANK", path),
                patch.object(bank, "REVIEW", path),
                patch.object(bank, "LOCK", sources),
                patch.object(bank, "registered", slow),
                patch("builtins.print"),
            ):
                bank.publish(["dev"])
                self.assertEqual(
                    bank.read(catalog)["dev"]["body"]["review"], "approved"
                )
                self.assertEqual(bank.read(catalog)["dev"]["survey"]["key"], "other")
                before = catalog.read_bytes()
                with self.assertRaises(RuntimeError):
                    with bank.updating(catalog) as change:
                        change.clear()
                        raise RuntimeError("interrupted publication")
                self.assertEqual(catalog.read_bytes(), before)


class TransferTest(unittest.TestCase):
    def test_packed_camera_visibility_agrees_with_direct_area_totals(self):
        study = local("angle_cost")
        rays = local("footprint")
        rng = np.random.default_rng(42)
        areas = rng.uniform(0.03, 1, 120)
        hits = rng.integers(0, 3, (8, len(areas)))
        good = np.packbits(hits == 1, axis=0, bitorder="little")[0]
        blue = np.packbits(hits == 2, axis=0, bitorder="little")[0]
        rows = study.scores(study.histogram(areas, good, blue))
        for mask in range(256):
            use = ((1 << np.arange(8)) & mask) != 0
            test, classes = rays.summaries(
                areas,
                (hits == 1) * use[:, None],
                (hits == 2) & use[:, None],
                np.zeros((8, 120, 3)),
            )
            for label, v in rows.items():
                self.assertAlmostEqual(test[label], v[mask], delta=0.000006)
            np.testing.assert_array_equal(classes, study.classify(good, blue, mask))
        with self.assertRaisesRegex(ValueError, "contradictory"):
            study.histogram(areas, good, good)

    def test_reflection_follows_pixel_centres_and_does_not_force_a_win(self):
        study = local("turns")
        face = dict(eyes=[211, 195], axis=[0.8, 0.6], pupil=58)
        reflected = study.reflection(face, 422)
        self.assertEqual(reflected["eyes"], [210, 195])
        self.assertEqual(reflected["axis"], [0.8, -0.6])
        self.assertEqual(study.reflection(reflected, 422), face)
        a = np.arange(7, dtype="f")
        ranked = study.rank("first", a, {"first": -a, "other": a})
        self.assertEqual(ranked["own"], -1)
        self.assertEqual(ranked["gap"], -2)
        self.assertEqual(ranked["closestAlternative"], "other")

    def test_matched_material_edge_reports_a_known_turn_and_rejects_occlusion(self):
        study = local("seam_review")
        # A 60-degree crease is exactly on the upper blue edge. The reverse
        # colour transition has no geometrical effect. Only the first may score.
        height, width = 1000, 220
        normals = np.zeros((height, width, 3), "f")
        normals[:, :, 2] = 1
        normals[230:] = [np.sqrt(0.75), 0, 0.5]
        blue = np.zeros((height, width), bool)
        blue[230:310] = True
        depth = np.zeros((height, width), "f")
        depth[230:] = 0.012
        valid = np.ones_like(blue)
        all_fields = dict(
            normal=normals,
            depth=depth,
            valid=valid,
            blueCoverage=blue,
            lowConfidence=np.ones_like(blue),
        )
        box = [0, 0, width, height]
        result, picture = study.inspect(all_fields, box)
        edge = result["bands"]["Neckline"]
        self.assertEqual(edge["degrees"]["sweep"], [0, 0, 60, 0, 0])
        self.assertEqual(edge["degrees"]["excess"], 60)
        self.assertEqual(edge["nominalMm"]["excess"], 12)
        self.assertEqual(result["bands"]["Lower edge"]["degrees"]["edge"], 0)
        self.assertEqual(edge["columns"], 119)
        self.assertEqual(result["bands"]["Waistband"]["columns"], 0)
        self.assertEqual(picture[230, 110].tolist(), [255, 235, 239])
        all_fields["lowConfidence"][228, 110] = False
        with self.assertRaisesRegex(ValueError, "high-confidence"):
            study.inspect(all_fields, box)
        valid[229, :] = False
        result, picture = study.inspect(all_fields, box)
        self.assertEqual(result["bands"]["Neckline"]["columns"], 0)
        self.assertFalse(picture[230, 110].any())

    def test_patch_reprojection_rejects_occlusion_material_and_back_faces(self):
        samples = local("body_samples")
        shape = (136, 136)
        camera = samples.Camera(np.eye(3), 100, [34, 34, 0])
        target = samples.Camera(np.eye(3), 100, [36, 34, 0])
        a = dict(
            camera=camera,
            factor=np.array([2, 2]),
            use=np.ones(shape, bool),
            tri=np.zeros(shape, int),
            z=np.ones(shape),
        )
        b = dict(
            camera=target,
            factor=np.array([2, 2]),
            use=np.ones(shape, bool),
            tri=np.zeros(shape, int),
            z=np.ones(shape),
        )
        normals = np.array([[0, 0, 1], [0, 0, -1]])
        y, x = np.mgrid[33:34, 24:30]
        a["use"][33, 24] = False
        b["use"][33, 29] = False
        b["z"][33, 30] = 1.05
        a["tri"][33, 27:29] = [-1, 1]
        q, selected = samples.match(a, b, normals, x, y)
        np.testing.assert_allclose(q[..., 0], x + 4)
        np.testing.assert_allclose(q[..., 1], y)
        self.assertEqual(selected.tolist(), [[False] * 5 + [True]])
        self.assertEqual(samples.capacity(np.ones((10, 20), bool)), 9)
        self.assertEqual(samples.capacity(np.zeros(shape, bool)), 0)
        # A hole near one corner moves the chosen window. A central
        # occluder defeats every 96-pixel window in the search rectangle.
        pair, _ = samples.witness(a, b, normals, (0, 0.5), 1)
        self.assertIsNotNone(pair)
        self.assertGreater(pair["squaredDistance"], 0)
        b["z"][70, 70] = 1.2
        pair, largest = samples.witness(a, b, normals, (0, 0.5), 1)
        self.assertIsNone(pair)
        self.assertLess(largest, samples.SIDE)

    def test_known_shift_in_patch_recovers_all_bands(self):
        samples = local("body_samples")
        source = np.random.default_rng(59).normal(128, 18, (96, 96, 3)).astype("f")
        b = np.roll(source, [4, -7], (0, 1))
        score = samples.differences(source, b)
        self.assertEqual(score["offset"], [-7, 4])
        self.assertGreater(score["aligned"]["fine"], 0.999)
        self.assertLess(abs(score["fixed"]["fine"]), 0.08)

    def test_freeze_identifies_a_changed_setting_and_program(self):
        module = local("contract")
        prior = {"sha256": {"file": "a"}, "budget": 6}
        module.verify(prior, prior.copy())
        with self.assertRaisesRegex(ValueError, "budget, file"):
            module.verify(prior, {"sha256": {"file": "b"}, "budget": 7})

    def test_head_transform_preserves_orientation_and_detects_resampling(self):
        module = local("patches")
        rng = np.random.default_rng(59)
        source = rng.random((35, 2)) * 180 + 40
        dst = np.array([[1.1, -0.05, 9], [0.1, 1.04, 21]])
        other = source @ dst[:, :2].T + dst[:, 2]
        matrix, residual = module.towards(np.eye(2, 3), source, other)
        self.assertEqual(residual, 0)
        np.testing.assert_allclose(matrix, dst, atol=1e-8)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            module.towards(np.eye(2, 3), source, other[:, ::-1])
        fields = rng.random((256, 256, 3)).astype("f") * 225
        report, _ = module.inspect(fields, fields, fields[:, ::-1].copy(), matrix)
        self.assertAlmostEqual(report["oblique"]["high"][0], 1, places=4)
        control = report["sameResampled"]["high"]
        self.assertGreater(control[0], 0.85)
        self.assertLess(control[1], 0.2)
        self.assertLess(abs(report["opposite"]["high"][0]), 0.04)
