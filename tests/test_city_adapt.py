"""Adapt measured windows to shops while retaining their source and uncertainty."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from thrum_pipeline.buildings.city import cli, shop_row, walkways
from thrum_pipeline.buildings.city.addresses import read
from thrum_pipeline.buildings.city.harbour import marking, ruler
from thrum_pipeline.buildings.city.plan import plans
from thrum_pipeline.buildings.city.streetscape import lamp_offset
from thrum_pipeline.receipts import sha256_file

KIT = Path(__file__).resolve().parents[1] / "examples" / "buildings" / "ashwick"


class ShopStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name).resolve()
        ruler.run(KIT / "rules.json", cls.root)
        cls.path = cls.root / "proposed" / "layout.json"
        cls.original = read(cls.path)

    def test_change_keeps_measurements_credits_and_flags(self):
        before = deepcopy(self.original)
        before.update(credit="Test attribution", link="source", license_url="terms")
        before["decisions"] = {"H01": "Compare jamb with second view"}
        first = before["openings"][0]
        first.update(state="inferred", flags=["unseen"])
        first.pop("measurement")
        record = deepcopy(before)
        result, style, report = shop_row.derive(before, 75)
        self.assertEqual(before, record)
        self.assertEqual(result["cuts"], before["cuts"])
        for key in (
            "credit",
            "link",
            "license_url",
            "decisions",
            "source_sha256",
            "scan",
        ):
            self.assertEqual(result[key], before[key])
        self.assertEqual(report["can_furnish"], ["H01", "H04"])
        self.assertEqual(len(result["openings"]), 39)
        self.assertEqual(result["openings"][0]["state"], "inferred")
        self.assertIn("unseen", result["openings"][0]["flags"])
        for orig, fitted, delta in zip(
            before["openings"], result["openings"], report["changes"], strict=True
        ):
            self.assertEqual(fitted["before_shop_fit"], orig["box"])
            self.assertEqual(fitted["box"], delta["fitted"])
            self.assertEqual(fitted["change_m"], delta["max_delta_m"])
            if delta["review"]:
                self.assertIn("shop fit over 30 cm", fitted["flags"])
                self.assertNotEqual(fitted["state"], "observed")
        self.assertGreater(report["review"], 0)
        houses = plans(result, style, ["H04"])
        self.assertEqual(houses[3].lot["shop"], "Bakery")
        self.assertEqual(len(houses[3].stairs), 3)
        self.assertEqual(len(houses[3].levels), 4)
        with self.assertRaisesRegex(ValueError, "6.7"):
            plans(result, style, ["H02"])

    def test_incomplete_or_contradictory_evidence_stops_the_build(self):
        for key in (
            "issues",
            "openings",
            "source_sha256",
            "scan",
            "cuts",
            "scale_basis",
        ):
            bad = deepcopy(self.original)
            del bad[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                shop_row.derive(bad, 75)
        for modify in (
            lambda x: x.update(issues=[{"id": "H02"}]),
            lambda x: x["cuts"].__setitem__(1, x["cuts"][1] + 0.1),
            lambda x: x["lots"][1].update(attic=[2, 15, 1, 1]),
            lambda x: x["openings"].pop(),
            lambda x: x["openings"].append(x["openings"][0]),
            lambda x: x["openings"][0].update(state="rejected"),
            lambda x: x["openings"][0].update(box=[1, 2, 1, 1]),
        ):
            bad = deepcopy(self.original)
            modify(bad)
            with self.assertRaises(ValueError):
                shop_row.derive(bad, 75)

    def test_repeat_or_revise(self):
        out = self.root / "copy"
        one = shop_row.prepare(self.path, 75, out)
        two = shop_row.prepare(self.path, 75, out)
        self.assertEqual(one, two)
        self.assertEqual(one["original"], sha256_file(self.path))
        style = read(out / "style.json")
        style["lots"][0]["label"] = "CUSTOM"
        original = json.dumps(style)
        (out / "style.json").write_text(original)
        with self.assertRaises(FileExistsError):
            shop_row.prepare(self.path, 75, out)
        self.assertEqual((out / "style.json").read_text(), original)

    def test_cli_addresses_and_asset_paths(self):
        p = cli.frontage_arguments(argparse.ArgumentParser())

        def options(*extra):
            return p.parse_args([str(KIT / "rules.json"), str(self.root), *extra])

        with patch.object(cli, "execute") as build:
            for opts in (
                ["--full", "H04"],
                ["--full", "H04", "--build"],
                ["--shops", "75", "--full", "H04"],
            ):
                with self.assertRaisesRegex(SystemExit, "Furnished"):
                    cli.frontage_execute(options(*opts))
            with self.assertRaisesRegex(SystemExit, "H01.*H04"):
                cli.frontage_execute(
                    options("--shops", "75", "--build", "--full", "H03")
                )
            proposal = cli.frontage_execute(options("--shops", "75"))
            self.assertEqual(proposal["can_furnish"], ["H01", "H04"])
            build.assert_not_called()
            cli.frontage_execute(options("--shops", "75", "--build", "--full", "H04"))
            build.assert_called_once()
            args = build.call_args.args[0]
            self.assertEqual(args.full, ["H04"])
            self.assertEqual(args.directory, self.root / "proposed/shops-75/street")
            self.assertEqual(args.cache, self.root / "lots")
            self.assertEqual(args.measured, args.directory.parent / "layout.json")


class MarkedInputs(unittest.TestCase):
    def test_prepare_and_replay_saved_marks_on_original_photo(self):
        source = KIT / "elevation.jpg"
        _, _, spec = marking.inspect(KIT / "rules.json")
        with tempfile.TemporaryDirectory() as name:
            dest = Path(name)
            parser = cli.frontage_arguments(argparse.ArgumentParser())
            command = [str(source), str(dest)]
            page = cli.frontage_execute(parser.parse_args([*command, "--mark"]))
            text = page.read_text()
            self.assertIn(spec["image_sha256"], text)
            self.assertIn("data:image/jpeg;base64,", text)
            self.assertNotIn("@@IMAGE@@", text)
            self.assertNotIn(str(source), text)
            saved = dest / "frontage-marks.json"
            saved.write_text(json.dumps(spec))
            args = [*command, "--marks", str(saved), "--desk"]
            report = cli.frontage_execute(parser.parse_args(args))
            result = Path(report["directory"])
            self.assertEqual(report["openings"], 39)
            self.assertTrue((result / "desk/index.html").is_file())
            with patch.object(ruler.edgegrid, "house", side_effect=AssertionError):
                second = cli.frontage_execute(parser.parse_args(args))
                self.assertEqual(result, Path(second["directory"]))
            spec["limits"]["scale_basis"] = "Second measurement"
            saved.write_text(json.dumps(spec))
            new, study = marking.prepare(source, saved, dest)
            self.assertNotEqual(study, result.parent)
            self.assertEqual(read(new)["rows"], spec["rules"]["rows"])
            self.assertTrue((result / "layout.json").is_file())
            new.write_text("{}")
            with self.assertRaises(FileExistsError):
                marking.prepare(source, saved, dest)

    def test_saved_marks_cannot_redirect_inputs_or_strip_credit(self):
        _, _, spec = marking.inspect(KIT / "rules.json")
        spec["credit"] = "Existing source notice"
        marking.validate(spec, spec)
        for mutate in (
            lambda x: x.pop("credit"),
            lambda x: x.update(image_sha256="changed"),
            lambda x: x["limits"].update(image="elsewhere"),
            lambda x: x["limits"].update(frontage=float("nan")),
            lambda x: x["limits"].update(baseline=[[0, 0], [200, 100]]),
            lambda x: x["rules"].update(limits="elsewhere"),
            lambda x: x["rules"]["rows"][2].pop(),
            lambda x: x["rules"]["divisions"].reverse(),
            lambda x: x["rules"]["divisions"].pop(),
            lambda x: x["rules"]["rows"][0].__setitem__(0, True),
        ):
            bad = deepcopy(spec)
            mutate(bad)
            with self.assertRaises(ValueError):
                marking.validate(spec, bad)


class Steps(unittest.TestCase):
    def test_street_furniture_and_raised_approaches(self):
        self.assertEqual(lamp_offset(3), 2.61)
        self.assertGreater(lamp_offset(5), 2.82)
        self.assertLess(lamp_offset(5), 3.1)
        w, ppm = walkways.WIDTH, walkways.PPM
        field = np.ones((round(w * ppm) + 1, 15 * ppm), np.float32)
        # Long stoops along the north wall need a wider choice of pavement.
        x = walkways.coords(7, 0)[0]
        field[: round(2.24 * ppm), x] = 0.1
        doors = {("N01/H04", "shop"): (5, 1.8), ("S01/H01", "shop"): (4, 1.35)}
        nodes, edges, errors = walkways.graph(field, doors, [0, 10])
        self.assertEqual(errors, [])
        self.assertGreater(nodes["N.cross.0"]["xz_m"][1], 2.16)
        self.assertEqual(nodes["N01/H04.shop"]["limit"], "bottom step")
        self.assertAlmostEqual(
            nodes["N01/H04.shop"]["xz_m"][1], 1.8 + 0.408, delta=1 / ppm
        )
        self.assertAlmostEqual(
            nodes["S01/H01.shop"]["xz_m"][1], w - 1.35 - 0.408, delta=1 / ppm
        )
        self.assertEqual(len([e for e in edges if e["kind"] == "approach"]), 2)
        field[:, x] = 0.1
        self.assertTrue(walkways.graph(field, doors, [0, 10])[2])
