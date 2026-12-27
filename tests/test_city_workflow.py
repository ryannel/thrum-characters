"""Public regression cases with local drawings. No provider, downloads or authoring engine."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from thrum_pipeline.buildings.city import (
    addresses,
    align,
    apertures,
    canopy,
    district,
    edit,
    frontages,
    neighbourhood,
    observe,
    plan,
    recipe,
    reuse,
    scout,
    timber,
    visits,
    walkways,
)
from thrum_pipeline.receipts import sha256_file

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "buildings"


def read(path):
    return json.loads(path.read_text())


class StreetWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_pavement_routes_across_both_end_crossings(self):
        crossings = [-1.275, 43.275]
        entries = {("N01/M01", "shop"): 3.5, ("S01/M03", "home"): 30}
        x, y = walkways.coords(42 + walkways.PAD, district.WIDTH)
        floor = np.full((y + 1, x + 1), 255, np.uint8)
        obstacle = np.zeros_like(floor)

        def network():
            distances = walkways.clearance(floor, obstacle, crossings)
            nodes, edges, errors = walkways.graph(distances, entries, crossings)
            return dict(nodes=nodes, edges=edges, passed=not errors), errors

        a = "N01/M01.shop"
        b = "S01/M03.home"
        graph, errors = network()
        self.assertEqual(errors, [])
        path = walkways.route(graph, a, b)
        self.assertIn("N.cross.0", path["nodes"])
        self.assertIn("S.cross.0", path["nodes"])
        self.assertNotIn("S.cross.1", path["nodes"])
        self.assertEqual(path["metres"], walkways.route(graph, b, a)["metres"])
        self.assertEqual(walkways.route(graph, b, b)["metres"], 0)
        with self.assertRaises(ValueError):
            walkways.route(graph, a, "unknown")
        # A bollard on the residential approach must invalidate the route.
        u, v = walkways.coords(30, district.WIDTH - 0.8)
        obstacle[v, u] = 255
        blocked, errors = network()
        self.assertTrue(any(b in e.get("edge", []) for e in errors))
        with self.assertRaises(ValueError):
            walkways.route(blocked, a, b)

    def test_address_index_exposes_evidence_by_lot_without_private_paths(self):
        layout = dict(
            calibration_sha256="hash",
            views=3,
            annotations_sha256="edit",
            private_path="source.jpg",
            openings=[
                dict(lot="M01", state="inferred"),
                dict(lot="M02", state="observed"),
                dict(lot="M02", state="review"),
            ],
        )
        item = addresses.support(layout, "M02")
        self.assertEqual(item["upper_windows"], dict(observed=1, review=1))
        self.assertEqual(item["corrections"], "edit")
        self.assertNotIn("source.jpg", json.dumps(item))
        self.assertEqual(addresses.support({}, "M03"), {"kind": "recipe"})

    def test_verify_an_address_detects_an_edited_master(self):
        lot = dict(path=".", id="M02", mode="shell")
        model = self.root / "building.glb"
        master = self.root / "master.blend"
        model.write_bytes(b"geometry")
        master.write_bytes(b"art")
        lot["glb_sha256"] = sha256_file(model)
        data = dict(**lot, blend_sha256=sha256_file(master))
        (self.root / "building.json").write_text(json.dumps(data))
        _, files = addresses.locate(self.root, self.root, lot, True)
        self.assertEqual(files["master"]["path"], "master.blend")
        master.write_bytes(b"my changes")
        with self.assertRaisesRegex(ValueError, "edited"):
            addresses.locate(self.root, self.root, lot, True)
        self.assertEqual(master.read_bytes(), b"my changes")

    def test_incomplete_surveys_cannot_close_a_gap_by_moving_neighbours(self):
        layout, style = recipe.recipe(0)
        for bad in [{"count": 7}, {"issues": ["M03 needs a review"]}]:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                plan.plans({**layout, **bad}, style)
        for index, changes in [
            (2, dict(left_corner=True)),
            (2, dict(corner=True)),
            (0, dict(left_corner=1)),
            (2, dict(extras=["boxes"])),
            (2, dict(extras=["board"])),
            (2, dict(extras=["shutter"])),
            (2, dict(extras=["sign", "awning"])),
            (2, dict(extras=["barber"])),
            (4, dict(extras=["sign", "sign"])),
            (4, dict(extras=["other"])),
        ]:
            trial = deepcopy(style)
            trial["lots"][index].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan.plans(layout, trial)
        layout, style = recipe.recipe(4)
        neighbourhood.curate(layout, style, 4, 0)
        self.assertEqual(len(plan.plans(layout, style, ["M03"])[2].levels), 4)

    def test_agent_patch_matches_example_and_keeps_source(self):
        district.layout(self.root, market=True)
        grid, entries = edit.recipes(self.root)
        request = read(EXAMPLES / "replace-shop.json")
        inventory = edit.inventory(self.root)
        self.assertEqual(request["base"], inventory["base"])
        self.assertEqual(len(inventory["lots"]), 60)
        self.assertEqual(edit.change(grid, entries, request), ["N03"])
        for value, file in zip(entries["N03"], ["layout.json", "style.json"]):
            self.assertEqual(value, read(EXAMPLES / "terrace-four" / file))
        self.assertEqual(inventory, edit.inventory(self.root))
        with self.assertRaisesRegex(ValueError, "revision"):
            edit.change(grid, entries, request)

    def test_mixed_kit_frontages_hold_the_measured_width(self):
        spec = EXAMPLES / "frontages.json"
        out = self.root / "street"
        grid = frontages.author(spec, out)
        self.assertEqual(frontages.author(spec, out), grid)
        self.assertEqual(grid["runs"], [20.8, 42.0])
        self.assertEqual([x["x"] for x in grid["cells"]], [0.0, 20.8, 33.8, 75.8])
        for pair, run in enumerate(grid["runs"]):
            for side in ("S", "N"):
                base = out / f"{side}{pair + 1:02}"
                self.assertAlmostEqual(
                    frontages.validate(
                        read(base / "layout.json"), read(base / "style.json")
                    ),
                    run,
                )
        idx = edit.inventory(out)
        self.assertEqual(len(idx["lots"]), 18)
        self.assertEqual(idx["lots"]["N01/T01"]["storeys"], 2)
        self.assertEqual(idx["lots"]["N02/M03"]["storeys"], 4)
        update = dict(
            base=idx["base"],
            edits=[dict(address="N01/T01", set=dict(label="OAK  GROCER"))],
        )
        self.assertEqual(edit.change(*edit.recipes(out), update), ["N01"])
        (out / "N01" / "style.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "Local row"):
            frontages.author(spec, out)

    def test_draft_review_and_incompatible_widths_fail_before_write(self):
        folder = self.root / "output"
        file = self.root / "street.json"
        survey, art = recipe.recipe(0)
        survey.update(
            openings=[{"state": "review"}, {"state": "inferred"}, {"state": "observed"}]
        )
        (self.root / "draft.json").write_text(json.dumps(survey))
        (self.root / "art.json").write_text(json.dumps(art))
        block = {
            "north": {"layout": "draft.json", "style": "art.json"},
            "south": {"count": 6, "seed": 3},
        }

        def save():
            file.write_text(json.dumps(dict(blocks=[block])))

        save()
        with self.assertRaisesRegex(ValueError, "2 uncertain"):
            frontages.author(file, folder)
        self.assertFalse(folder.exists())
        block["north"]["accept_draft"] = True
        block["length"] = 42.1
        save()
        with self.assertRaisesRegex(ValueError, "Unequal"):
            frontages.author(file, folder)
        self.assertFalse(folder.exists())
        del block["length"]
        save()
        grid = frontages.author(file, folder)
        self.assertEqual(grid["frontages"]["N01"]["uncertain"], 2)
        self.assertEqual(grid["frontages"]["N01"]["origin"], "imported")

    def test_varied_pavement_widths_allow_disjoint_kerb_objects(self):
        for length in (14, 20.8, 21, 35.001, 42, 53.811, 72):
            for seed in range(6):
                used = [
                    (x, 0.75)
                    for _, x, _, _ in neighbourhood.landscape(
                        dict(market_seed=seed), length
                    )
                ]
                count = round(length / 14)
                used.extend(((k + 0.5) * length / count, 0.34) for k in range(count))
                for x, r in zip(
                    neighbourhood.stations(seed, length), (0.88, 0.91, 0.33)
                ):
                    self.assertTrue(all(abs(x - u) > r + s + 0.14 for u, s in used))
                    self.assertTrue(r <= x <= length - r)
                    used.append((x, r))

    def test_validation_precedes_district_edits(self):
        grid = district.layout(self.root, 1, 71, True)
        inventory = edit.inventory(self.root)
        self.assertEqual(2, len(grid["cells"]))
        for key, value in [("x", 0), ("id", "../N01"), ("opposite", False)]:
            bad = deepcopy(grid)
            bad["cells"][1][key] = value
            with self.assertRaisesRegex(ValueError, "transform"):
                district.check_grid(bad)
        self.assertEqual(
            visits.address_map(["S01/M03", "N01/M03", "S01/M05"], grid),
            {"S01": ["M03", "M05"], "N01": ["M03"]},
        )
        for invalid_visits in [
            ["S01/../M"],
            ["S01/.."],
            ["S01/Road"],
            ["S01/M03", "S01/M03"],
            ["W10/M03"],
        ]:
            with self.assertRaises(ValueError):
                visits.address_map(invalid_visits, grid)
        for address, fields in [
            ("N01/M88", {"label": "SHOP"}),
            ("../M02", {"paint": "Pine"}),
            ("N01/M03", {"width": 6.2}),
            ("N01/M03", {"dormers": True}),
            ("N01/M03", {"label": "<q>"}),
            ("N01/M03", {"extras": ["barber"]}),
        ]:
            with self.assertRaises(ValueError):
                edit.change(
                    *edit.recipes(self.root),
                    {
                        "base": inventory["base"],
                        "edits": [dict(address=address, set=fields)],
                    },
                )
        self.assertEqual(inventory, edit.inventory(self.root))

    def test_edited_artifacts_are_protected_on_cache_hits_and_misses(self):
        folder = self.root / "N01"
        district.layout(self.root, 1, 0, False)
        for layer in reuse.LAYERS:
            (folder / f"{layer}.glb").write_bytes(b"test bytes")
            (folder / f"{layer}.json").write_text(json.dumps({"id": layer}))
        version = "A"
        reuse.commit(folder, version)
        key = reuse.inputs(folder, version)
        layers = reuse.verify(folder, key)
        self.assertEqual(tuple(r["id"] for r in layers), reuse.LAYERS)
        self.assertIsNone(reuse.verify(folder, reuse.inputs(folder, "B")))
        (folder / "block.glb").write_bytes(b"artist-edited")
        for rev in [key, "another"]:
            with self.assertRaisesRegex(ValueError, "Preserve"):
                reuse.verify(folder, rev)

    def test_timber_casements_and_attic_slopes(self):
        drawing, art = [
            read(EXAMPLES / "timber" / file) for file in ("layout.json", "style.json")
        ]
        row = timber.plans(drawing, art)
        self.assertAlmostEqual(sum(lot.w for lot in row), drawing["length"])
        self.assertEqual(timber.profile(row[0], 2.9), 9.87)
        with self.assertRaisesRegex(ValueError, "exterior"):
            timber.plans(drawing, art, [row[0].id])
        drawing["lots"][0]["attic"][1] += 1.3
        with self.assertRaisesRegex(ValueError, "roof slope"):
            timber.plans(drawing, art)

    def test_cutouts_and_window_probes(self):
        pts = np.array([[0, 0, 2], [1, 0, 2], [0, 1, 2]])
        mask = np.array([[False, True], [True, True]])
        self.assertFalse(apertures.covers(0.1, 0.2, pts, pts[:, :2], mask))
        self.assertTrue(apertures.covers(0.68, 0.21, pts, pts[:, :2], mask))
        self.assertEqual(
            Counter(k for k, _, _ in apertures.probes([2, 4, 1.3, 1.6], False)),
            {"glass": 12, "void": 12, "jamb": 2, "frame": 4},
        )
        pixels = canopy.atlas()
        self.assertEqual(pixels.shape, (640, 640, 4))
        self.assertTrue(0.15 < (pixels[:, :, 3] > 0).mean() < 0.75)
        self.assertFalse(np.any(pixels[319:321, :, 3]))
        for z in [3.0, 3.9, 4.1, 4.8, 5.6, 6.8]:
            for y in np.linspace(-7, 1, 36):
                _, v, _ = canopy.prune((31.0, y, z), -2.64)
                self.assertLess(v, -1.60 if z <= 4.1 else -0.63)

    def drawing(self):
        rng = np.random.default_rng(108)
        panel = np.full((492, 656), 175, np.uint8)
        for _ in range(500):
            x, y = rng.integers([11, 11], [643, 480])
            cv2.circle(
                panel, (x, y), int(rng.integers(2, 10)), int(rng.integers(30, 228)), -1
            )
        cv2.imwrite(str(self.root / "first.png"), panel)
        a = np.float32([[0, 0], [655, 0], [0, 491], [655, 491]])
        b = np.float32([[51, 81], [637, 16], [42, 423], [625, 478]])
        h = cv2.getPerspectiveTransform(a, b)
        photo = cv2.warpPerspective(panel, h, (656, 492), borderValue=255)
        cv2.imwrite(str(self.root / "next.png"), photo)
        cv2.imwrite(str(self.root / "blank.png"), np.zeros_like(panel))
        return dict(
            length=16,
            height=12,
            ppm=41,
            band=4,
            cuts_m=[0, 8, 16],
            views=[
                dict(
                    file="first.png",
                    pairs=[
                        [x, y, (x + 0.5) / 41, 12 - (y + 0.5) / 41]
                        for x, y in a.tolist()
                    ],
                    position=[8, -16, 1.7],
                ),
                dict(file="next.png"),
                dict(file="blank.png"),
            ],
        ), h

    def test_automatic_retake_uses_no_camera_or_controls_and_declines_blank(self):
        config, h = self.drawing()
        path = self.root / "input.json"
        path.write_text(json.dumps(config))
        out = self.root / "result"
        report = align.align(path, out)
        self.assertEqual(
            [x["status"] for x in report["views"]], ["anchor", "automatic", "review"]
        )
        self.assertEqual(report["output_sha256"], sha256_file(out / "calibration.json"))
        estimated = read(out / "calibration.json")
        _, _, frames = observe.register(estimated, out)
        self.assertEqual(len(frames), 2)
        pts = np.array([[39, 33], [440, 310], [326, 111], [220, 419]], float)
        projected = align.transform(np.asarray(frames[1]["H"]), align.transform(h, pts))
        np.testing.assert_allclose(projected, pts, atol=0.65)
        with self.assertRaisesRegex(ValueError, "separate"):
            align.align(out / "calibration.json", out)

    def test_masks_and_hashes_follow_the_source(self):
        cfg, _ = self.drawing()
        view = cfg["views"][0]
        cfg["views"] = [view]
        view["sha256"] = sha256_file(self.root / view["file"])
        view["exclude"] = [[[242, 146], [328, 146], [328, 231], [242, 231]]]
        _, counts, info = observe.register(cfg, self.root)
        self.assertEqual((counts[170, 269], counts[91, 131]), (0, 1))
        self.assertEqual(info[0]["mask_count"], 1)
        p = self.root / "camera.json"
        p.write_text(json.dumps(cfg))
        plan = scout.scout(p, self.root / "suggestions.json", budget=2)
        self.assertIn(len(plan["proposed"]), [1, 2])
        self.assertGreater(plan["proposed"][0]["unseen_m2"], 0)
        with self.assertRaisesRegex(ValueError, "distinct"):
            observe.register(cfg, self.root, [0, 0])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            observe.register(dict(cfg, views=[view, view]), self.root)
        view["sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "source"):
            observe.register(cfg, self.root)


if __name__ == "__main__":
    unittest.main()
