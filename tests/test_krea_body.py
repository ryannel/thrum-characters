"""Camera, coverage, spending and comparison controls for the private Krea study."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from tests.body_imports import study_imports

with study_imports():
    import krea_bob as bob
    import krea_camera as camera
    import krea_casting as casting
    import krea_cast_review as casting_checks
    import krea_cast_compare as shortlist
    import krea_pod as rental
    import krea_catalog as catalog
    import krea_consistency as consistency
    import krea_context as context
    import krea_correspondence as correspondence
    import krea_cross as cross
    import krea_fiducials as manual
    import krea_headlight as headlight
    import krea_heads as heads
    import krea_landmarks as marks
    import krea_latent as sections
    import krea_latent_run as positions
    import krea_latent_detail as experiments
    import krea_flash_guide as illumination
    import krea_flash_plan as capture
    import krea_flash_proof as comparison
    import krea_flash_checks as skin
    import krea_fill as fill
    import krea_fill_run as fill_run
    import krea_fill_plan as lighting_plan
    import krea_multi as sensors
    import krea_optics as optics
    import krea_overlap as overlap
    import krea_project as projector
    import krea_quality as fields
    import krea_refit as fitted
    import krea_relief as relief
    import krea_repeat as repeat
    import krea_roots as recipes
    import krea_series as series
    import krea_spend as costs
    import krea_switch as prompt_stage
    import krea_rawpod as timed_rental
    import krea_seed_guide as seed_guide
    import krea_seed_geometry as seed_geometry
    import krea_seed_checks as seed_checks
    import krea_seed_proof as seed_proof
    import krea_seed_plan as seed_plan
    import krea_transfer as transfer
    import krea_trial as checks
    import krea_turn_detail as details
    import krea_tint as tint
    import krea_tint_detail as tint_detail
    import krea_tint_review as tint_review
    import krea_smile as smile
    import krea_smile_review as smile_review
    import krea_variation as variation
    import krea_variation_review as eye_review
    import krea_fit as outfit
    import krea_fit_review as outfit_review
    import krea_fit_angle as fit_angle
    import krea_fit_pose as fit_pose
    import krea_fit_sheet as fit_sheet
    import krea_fit_ciara as fit_ciara
    import krea_fit_regions as fit_regions
    import krea_fit_repeat as fit_repeat
    import krea_fit_pack as fit_pack
    import krea_fit_angles as fit_angles
    import krea_fit_depth as fit_depth
    import krea_fit_bare as fit_bare
    import krea_fit_model as fit_model
    import krea_fit_contours as fit_contours
    import krea_fit_points as fit_points
    import krea_fit_shape as fit_shape
    from krea_fit_stage import contour
    import krea_windows as windows
    from krea_surface import suppress


class OutfitTrials(unittest.TestCase):
    def test_only_confirmed_fitting_windows_are_used(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.assertEqual(outfit.confirmed(path), 30)
            (path / "pod.json").write_text(
                json.dumps(dict(name="fit", requested="2026-12-23T17:49:03Z"))
            )
            for name, end in [
                ("fit", "18:49:03"),
                ("wrong", "18:49:03"),
                ("fit", "18:49:04"),
                ("fit", "20:19:03"),
                ("fit", "20:49:03"),
            ]:
                (path / "billing.json").write_text(
                    json.dumps(dict(name=name, stopAt="2026-12-23T" + end + "Z"))
                )
                if name == "fit" and end in ("18:49:03", "20:19:03"):
                    self.assertEqual(outfit.confirmed(path), 60 if end == "18:49:03" else 150)
                else:
                    with self.assertRaises(ValueError):
                        outfit.confirmed(path)
            with (
                patch.dict(outfit.os.environ, THRUM_OFFLINE="1"),
                patch.object(outfit.session, "verify") as verify,
            ):
                with self.assertRaises(ValueError):
                    outfit.review_time(60)
                verify.assert_not_called()

    def test_outfit_comparison_uses_only_the_named_joint_drawing(self):
        stub = {
            n: {"class_type": op, "inputs": {}}
            for n, op in zip(
                ("base", "clip", "vae", "decode", "save"),
                ("UNETLoader", "CLIPLoader", "VAELoader", "VAEDecode", "SaveImage"),
            )
        }
        with patch.object(outfit, "a1", return_value=stub):
            batch = outfit.cases("fronts")
            self.assertEqual(len(batch), 12)
            for name, g in batch.items():
                outfit.validate(g)
                self.assertEqual(g["sampler"]["inputs"]["seed"], 707)
                if name.startswith("raw"):
                    self.assertNotIn("pose", g)
                    self.assertNotIn("guide", g)
                else:
                    self.assertEqual(
                        g["guide"]["inputs"]["image"], "studyfitopenfront832.png"
                    )
                    self.assertEqual(g["pose"]["inputs"]["lora_name"], outfit.POSE)
            for key in ("one", "two"):
                self.assertEqual(
                    batch["raw" + key]["positive"]["inputs"]["text"],
                    batch[key]["positive"]["inputs"]["prompt"],
                )
            self.assertEqual(
                batch["one"]["positive"]["inputs"]["prompt"].replace(
                    outfit.OUTFITS["one"], outfit.OUTFITS["two"]
                ),
                batch["two"]["positive"]["inputs"]["prompt"],
            )
            batch["one"]["pose"]["inputs"]["lora_name"] = "other.safetensors"
            with self.assertRaises(ValueError):
                outfit.validate(batch["one"])
            batch["two"]["guide"]["inputs"]["image"] = "unrelated.png"
            with self.assertRaises(ValueError):
                outfit.validate(batch["two"])

    def test_waist_width_without_foreground_gaps(self):
        test = np.full((1248, 832, 3), 200, dtype=np.uint8)
        test[:, 300:535] = [41, 90, 85]
        test[399:502, 300:345] = [180, 130, 120]
        test[550:670, 270:300] = [41, 90, 85]
        self.assertEqual(
            outfit_review.garment_widths(test),
            dict(chest=235.0, waist=190.0, hip=265.0),
        )
        test[404:490, :] = [170, 140, 130]
        with self.assertRaisesRegex(ValueError, "waist"):
            outfit_review.garment_widths(test)

    def test_hourglass_guide_preserves_hands_and_feet(self):
        for view in ("front", "profile"):
            orig, hands = outfit_review.points(view, 832)
            changed, fingers = outfit_review.points("long" + view, 832)
            np.testing.assert_array_equal(hands, fingers)
            shift = np.zeros_like(orig)
            shift[[8, 11], 1] = -37.44
            shift[[9, 12], 1] = -18.72
            np.testing.assert_allclose(changed, orig + shift)
        with patch.object(
            outfit,
            "a1",
            return_value={k: {} for k in ("base", "clip", "vae", "decode", "save")},
        ):
            batch = outfit.cases("hourglass")
            for view in ("", "side"):
                tests = [batch[k + view] for k in ("h2", "h3", "h5")]
                self.assertEqual(tests[0]["positive"], tests[1]["positive"])
                self.assertNotEqual(tests[0]["guide"], tests[1]["guide"])
                self.assertEqual(tests[1]["guide"], tests[2]["guide"])
                self.assertNotEqual(tests[1]["pose"], tests[2]["pose"])

    def test_diagonal_perspective_retains_orientation(self):
        project = outfit_review.points
        side_a, _ = project("lenslongquarter", 832)
        side_b, _ = project("lenslongrightquarter", 832)
        np.testing.assert_allclose(side_a[10, 0] + side_b[13, 0], 832, atol=0.1)
        self.assertGreater(side_a[13, 1] - side_a[10, 1], 30)
        self.assertLess(side_b[13, 1] - side_b[10, 1], -30)
        self.assertTrue(np.all((side_a[:, 1] > 0) & (side_a[:, 1] < 1248)))
        self.assertTrue(np.all((side_b[:, 1] > 0) & (side_b[:, 1] < 1248)))
        with self.assertRaises(ValueError):
            project("lensfront", 832)

    def test_arm_clearance_leaves_the_floor_and_head_fixed(self):
        project = outfit_review.points
        previous, hands = project("closerightquarter", 832)
        raised, changed = project("reachcloserightquarter", 832)
        same = [0, 1, 2, 5, *range(8, 18)]
        np.testing.assert_array_equal(previous[same], raised[same])
        for src, dst in zip(hands, changed):
            self.assertLess(float(dst[:, 1].mean()), float(src[:, 1].mean()))

    def test_diagonal_offsets_require_visible_heel_and_toe(self):
        pose = np.zeros((33, 3))
        pose[29:33, 0] = [100, 400, 213, 492]
        pose[[29, 31, 32], 2] = 1.0
        self.assertEqual(fit_angle.offsets(pose, 1), [113, None])
        self.assertEqual(fit_angle.offsets(pose, -1), [-113, None])
        pixels = np.full((1248, 832, 3), 195, dtype=np.uint8)
        pixels[:, 320:490] = [42, 84, 83]
        pixels[330:375, 490:540] = pixels[570:610, 230:320] = [42, 84, 83]
        s = fit_angle.span(pixels)
        self.assertEqual(
            (s["waistSpan"], s["bustReach"], s["seatReach"]), (170, 50, 90)
        )
        with self.assertRaises(ValueError):
            fit_angle.span(pixels[:900])

    def test_relaxed_turn_has_four_complete_poses_and_controlled_prompt(self):
        from io import BytesIO

        with Image.open(BytesIO(fit_pose.drawing("restsheet", 1792))) as image:
            self.assertEqual(image.size, (1792, 1024))
            for tile in np.hsplit(np.asarray(image), 4):
                self.assertTrue(tile.any())
                self.assertFalse(tile[[0, -1]].any() or tile[:, [0, -1]].any())
        with patch.object(
            outfit,
            "a1",
            return_value={k: {} for k in ("base", "clip", "vae", "decode", "save")},
        ):
            for sheet in (True, False):
                for two in (True, False):
                    raw = outfit.relaxed(sheet, two)
                    guided = outfit.resting_guide(sheet, two)
                    self.assertEqual(
                        raw["positive"]["inputs"]["text"],
                        guided["positive"]["inputs"]["prompt"],
                    )
                    self.assertEqual(raw["latent"], guided["latent"])
                    self.assertNotIn("guide", raw)
            for n, g in outfit.cases("bodyrefs").items():
                self.assertTrue(
                    g["guide"]["inputs"]["image"].startswith("studyfitopenreach")
                )
                if n not in ("b1", "b2"):
                    self.assertEqual(
                        g["sampler"]["inputs"]["latent_image"], ["abdomen", 0]
                    )
            for g in outfit.cases("ease").values():
                self.assertNotIn("guide", g)
                self.assertEqual(g["sampler"]["inputs"]["add_noise"], "disable")

    def test_turn_sheet_screen_rejects_a_fifth_body_and_ignores_floor(self):
        image = np.full((256, 448, 3), 198, dtype=np.uint8)
        for i in range(4):
            image[18:244, 22 + 85 * i : 74 + 85 * i] = [62, 92, 83]
        screen = fit_sheet.screen(image)
        self.assertEqual(screen["heightSpan"], 0)
        self.assertEqual(screen["nearestEdge"], 12)
        image[18:244, 362:414] = [62, 92, 83]
        self.assertEqual(fit_sheet.screen(image)["counts"], [5, 5, 5])
        image[228:] = [88, 52, 17]
        self.assertEqual(fit_sheet.teal_panels(image)["counts"], [5, 5, 5])
        with self.assertRaises(ValueError):
            fit_sheet.screen(image[:, :100])

    def test_relaxed_camera_guides_fit_the_canvas(self):
        for view in list(fit_pose.VIEWS)[:10]:
            p, hands = fit_pose.points("still" + view, 768)
            self.assertEqual(p.shape, (18, 3))
            self.assertEqual(len(hands), 2)
            xy = np.concatenate((p, *hands))[:, :2]
            self.assertTrue(np.all(xy > 8))
            self.assertTrue(np.all(xy < (760, 1144)))
        # The ankle is nearer than the neck from below, further away from above.
        for view, sign in [("lowright", 1), ("topright", -1)]:
            p, _ = fit_pose.points("still" + view, 768)
            self.assertGreater((p[[10, 13], 2].mean() - p[1, 2]) * sign, 0)
        with self.assertRaises(ValueError):
            fit_pose.points("stilltest", 768)

    def test_depth_range_has_one_channel_and_matches_joint_projection(self):
        from io import BytesIO

        for view in ("lowright", "topright", "rightquarter", "right"):
            p, _ = fit_pose.points("still" + view, 768)
            raw = fit_depth.surface(view, 768)
            with Image.open(BytesIO(raw)) as im:
                depth = np.array(im)
            self.assertEqual(depth.shape, (1152, 768))
            self.assertEqual(depth.max(), 255)
            self.assertFalse(depth[:16].any() or depth[-16:].any())
            self.assertFalse(depth[:, :16].any() or depth[:, -16:].any())
            for x, y, _ in p[1:14]:
                row, col = round(y), round(x)
                self.assertTrue(depth[row - 8 : row + 9, col - 8 : col + 9].any())
        with self.assertRaises(ValueError):
            fit_depth.surface("lowright", 4096)

    def test_depth_forms_change_the_torso_without_moving_the_face_or_feet(self):
        x, _ = fit_depth.body("relaxed", -18, -40, 10, 2)
        y = fit_depth.build_form(x)
        np.testing.assert_array_equal(x[:, 1], y[:, 1])
        np.testing.assert_allclose(x[x[:, 1] > 6], y[x[:, 1] > 6], atol=0.001)
        np.testing.assert_allclose(x[x[:, 1] < -6], y[x[:, 1] < -6], atol=0.001)
        self.assertGreater((y[:, 2] - x[:, 2]).max(), 0.30)
        self.assertGreater((x[:, 2] - y[:, 2]).max(), 0.30)
        self.assertEqual(set(fit_depth.RING), set(fit_depth.TEN))
        for side in ("rightquarter", "lowright", "topright"):
            self.assertNotEqual(
                fit_depth.surface("freeform" + side, 768),
                fit_depth.surface("free" + side, 768),
            )

    def test_independent_posterior_control_preserves_the_front_and_side_width(self):
        x, _ = fit_depth.body("relaxed", -18, -40, 10, 2)
        shallow = fit_depth.build_form(x, seat=0.25)
        deep = fit_depth.build_form(x, seat=0.53)
        np.testing.assert_array_equal(shallow[:, :2], deep[:, :2])
        np.testing.assert_array_equal(shallow[x[:, 2] >= 0.3], deep[x[:, 2] >= 0.3])
        self.assertGreater((shallow[:, 2] - deep[:, 2]).max(), 0.20)
        with self.assertRaises(ValueError):
            fit_depth.projection("roundfront")

    def test_bust_and_waist_changes_have_independent_axes(self):
        x, _ = fit_depth.body("relaxed", -18, -40, 10, 2)
        shallow = fit_depth.build_form(x, bust=0.28)
        deep = fit_depth.build_form(x, bust=0.56)
        np.testing.assert_array_equal(shallow[:, :2], deep[:, :2])
        np.testing.assert_array_equal(shallow[x[:, 2] <= 0.18], deep[x[:, 2] <= 0.18])
        self.assertGreater((deep[:, 2] - shallow[:, 2]).max(), 0.18)
        wide = fit_depth.build_form(x, taper=-0.045)
        narrow = fit_depth.build_form(x, taper=0.115)
        np.testing.assert_array_equal(wide[:, 1:], narrow[:, 1:])
        self.assertGreater((abs(wide[:, 0]) - abs(narrow[:, 0])).max(), 0.09)
        for invalid in ("lessfreeformfront", "moreroundfreeformright", "relaxfreeformright"):
            with self.assertRaises(ValueError):
                fit_depth.projection(invalid)

    def test_camera_clearance_and_head_framing(self):
        low = fit_depth.visibility("freeformlowright")
        clear = fit_depth.visibility("gentlefreeformlowright")
        self.assertLess(low["chinVisible"], 0.8 * low["chinProjected"])
        self.assertEqual(clear["chinVisible"], clear["chinProjected"])
        old = fit_depth.visibility("formrightquarter")
        new = fit_depth.visibility("freeformrightquarter")
        self.assertLess(new["handsOverBody"], old["handsOverBody"] * 0.2)
        for n in ("freeformrightquarter", "freeformfront"):
            q, _, w, h = fit_depth.projection(n)
            p, _, _, _ = fit_depth.projection("head" + n)
            np.testing.assert_array_equal(q[:, 2], p[:, 2])
            self.assertAlmostEqual(p[:, 1].min(), h * 0.085, places=2)
            self.assertGreater(np.ptp(p[:, 0]), w)

    def test_feature_edge_measurements_ignore_isolated_specks(self):
        a = np.full((1152, 768, 3), 160, np.uint8)
        a[300:385, 335:477] = [32, 87, 95]
        a[460:640, 273:451] = [32, 87, 95]
        a[510:580, 112] = [42, 75, 120]
        self.assertEqual(fit_contours.edges(a)["12"], dict(chestFront=476, shortsRear=273, shortsFront=450))
        with self.assertRaises(ValueError):
            fit_contours.edges(a[:700])

    def test_width_counts_the_central_run_and_excludes_separated_arms(self):
        a = np.zeros((1152, 768), bool)
        a[427, 300:460] = True
        a[427, 191:260] = True
        a[427, 500:598] = True
        self.assertEqual(fit_shape.centre_span(a, 427), 160)
        a[427, 384] = False
        with self.assertRaises(ValueError):
            fit_shape.centre_span(a, 427)

    def test_fixed_region_search_recovers_a_single_displacement(self):
        a = np.random.default_rng(42).standard_normal((88, 104)).astype("f")
        b = np.roll(a, (3, -4), axis=(0, 1))
        keep = np.zeros(a.shape, bool)
        keep[18:67, 24:80] = True
        self.assertEqual(fit_points.shifts(a, b, keep), [1.0, -4, 3])
        self.assertIsNone(fit_points.shifts(a, np.zeros_like(a), keep))
        with self.assertRaises(ValueError):
            fit_points.shifts(a, b, ~keep)

    def test_close_and_figure_diagnostics_reuse_exact_pilots(self):
        with patch.object(
            outfit, "a1",
            return_value={k: outfit.node(op) for k, op in (
                ("base", "UNETLoader"), ("clip", "CLIPLoader"), ("vae", "VAELoader"),
                ("decode", "VAEDecode"), ("save", "SaveImage"),
            )},
        ):
            pilot = {**fit_model.variants(), **fit_model.uniform_test()}
            for head in (True, False):
                group = fit_model.head_series() if head else fit_model.body_series()
                items = fit_model.diagnostic_names(head)
                self.assertEqual(len(group), 7 if head else 8)
                self.assertEqual(len(set(items.values())), 10)
                self.assertEqual(set(items), set(fit_depth.TEN))
                for view, n in items.items():
                    graph = {**pilot, **group}[n]
                    expected = (
                        fit_model.grain(view, 0.52, detail=False)
                        if head else fit_model.whole(view)
                    )
                    self.assertEqual(graph, expected)
                    self.assertEqual("field" in graph, not head)
                    images = [v["inputs"]["image"] for v in graph.values()
                              if v["class_type"] == "LoadImage"]
                    self.assertEqual(len(images), 2 if head else 3)
                    for filename in images:
                        self.assertTrue(filename.startswith("studyfitdepth"))
                        self.assertTrue(filename.endswith(view + "768.png"))

    def test_synthetic_freckles_do_not_require_a_photo(self):
        points = np.array([[0, 3.8, 1.2], [0, 0, 1.0], [.35, 7.284, 1.26], [.2,8.1,.7]])
        eyes = np.array([False,False,True,False])
        a = fit_model.colour(points, eyes, np.zeros(4,bool), np.ones(4))
        np.testing.assert_array_equal(a[:2], np.stack([fit_model.FABRIC]*2))
        self.assertGreater(a[2,1], a[2,0])
        b = fit_model.colour(points[::-1],eyes[::-1],np.zeros(4,bool), np.ones(4))
        np.testing.assert_allclose(a,b[::-1])
        with self.assertRaises(ValueError):
            fit_model.guide("photofront", 768)

    def test_ciara_uses_verified_original_text_but_only_stock_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "oid").write_bytes(b"{}")
            with (
                patch.object(fit_ciara, "SOURCE", path),
                patch.dict(fit_ciara.RECIPES, demo=("oid", "wrong")),
            ):
                with self.assertRaisesRegex(ValueError, "recipe"):
                    fit_ciara.original("demo")
        for f, v in fit_ciara.RECIPES.items():
            if not (fit_ciara.SOURCE / v[0]).is_file():
                self.skipTest("Private recipes absent")
            data, variant = fit_ciara.original(f)
            self.assertIn(variant["negative"].encode(), fit_ciara.original_text(f))
            self.assertEqual(data["seed"], 707)
        with patch.object(
            outfit,
            "a1",
            return_value={k: {} for k in ("base", "clip", "vae", "decode", "save")},
        ):
            batch = outfit.cases("balance")
            tails = set()
            for g in batch.values():
                self.assertNotIn("guide", g)
                self.assertEqual(g["sampler"]["inputs"]["cfg"], 1.5)
                self.assertEqual(g["sampler"]["inputs"]["seed"], 707)
                self.assertNotIn(
                    "LatentUpscale", [a.get("class_type") for a in g.values()]
                )
                tails.add(g["positive"]["inputs"]["text"].split(" standing on ", 1)[1])
            self.assertEqual(len(tails), 1)
            pairs = outfit.cases("smallturn")
            for left, right in [("x1", "x2"), ("x3", "x4")]:
                a, b = pairs[left], pairs[right]
                self.assertEqual(
                    a["positive"]["inputs"]["text"], b["positive"]["inputs"]["prompt"]
                )
                self.assertEqual(a["latent"], b["latent"])
                w, h = [b["latent"]["inputs"][k] for k in ("width", "height")]
                self.assertLessEqual(w * h, 1024**2)
            neutral = fit_ciara.parts_only()
            for baseline in (neutral, fit_ciara.parts_only(True, True)):
                text = baseline["positive"]["inputs"]["text"]
                for term in (
                    "tall",
                    "long-legged",
                    "hourglass",
                    "athletic",
                    "nipped-in",
                ):
                    self.assertNotIn(term, text.lower())
            experiment = outfit.cases("featureonly")
            for key, seat, bust in [
                ("a0", False, False),
                ("a1b", True, False),
                ("a2b", False, True),
                ("a3b", True, True),
            ]:
                item = experiment[key]
                self.assertEqual(neutral["negative"], item["negative"])
                self.assertEqual(neutral["sampler"], item["sampler"])
                p = item["positive"]["inputs"]["text"]
                self.assertEqual("round butt" in p, seat)
                self.assertEqual("natural breasts" in p, bust)
            with self.assertRaises(ValueError):
                fit_ciara.part_trial("seat", "seat")
            mix = outfit.cases("transition")["s3"]
            self.assertEqual(mix["early"]["inputs"]["end_at_step"], 1)
            self.assertEqual(mix["sampler"]["inputs"]["latent_image"], ["early", 0])
            self.assertEqual(mix["early"]["inputs"]["positive"], ["initial", 0])
            self.assertEqual(mix["sampler"]["inputs"]["positive"], ["positive", 0])
            sheet = outfit.cases("rowtest")
            halves = outfit.cases("localtext")
            for key, total in [("u1", 4), ("u2", 3), ("u3", 7), ("u4", 7)]:
                g = halves[key]
                self.assertEqual(g["positive"], sheet["y3"]["positive"])
                self.assertEqual(g["masked"]["inputs"]["mask"], [f"zone{total - 1}", 0])
                self.assertEqual(g["sampler"]["inputs"]["positive"], ["whole", 0])
                self.assertNotIn(
                    "LatentUpscale", [v.get("class_type") for v in g.values()]
                )
                self.assertNotIn("LoadImage", [v.get("class_type") for v in g.values()])
                if key != "u4":
                    self.assertEqual(g["inset"], sheet["y1"]["positive"])
            with self.assertRaises(ValueError):
                fit_regions.local_text(halves["u1"], neutral, [(64, 144, 48, 48, 32)])
            base = outfit.cases("plainturn")
            for label, item in base.items():
                phrase = item["positive"]["inputs"]["text"]
                self.assertEqual("very round butt" in phrase, label in ("e1", "e3"))
                self.assertEqual("natural breasts" in phrase, label in ("e2", "e3"))
                self.assertNotIn("hips", item["negative"]["inputs"]["text"])
                self.assertNotIn("hourglass", phrase)
            for item in outfit.cases("taper").values():
                self.assertEqual(item["negative"], base["e3"]["negative"])
                self.assertEqual(item["sampler"], base["e3"]["sampler"])
            narrow = outfit.cases("isolate")
            self.assertEqual(narrow["i1"]["inset"], halves["u3"]["inset"])
            self.assertEqual(narrow["i2"]["inset"], halves["u4"]["inset"])
            self.assertEqual(
                narrow["i3"]["early"]["inputs"]["positive"], ["positive", 0]
            )
            self.assertEqual(
                narrow["i3"]["sampler"]["inputs"]["positive"], ["whole", 0]
            )
            self.assertEqual(
                narrow["i3"]["sampler"]["inputs"]["latent_image"], ["early", 0]
            )
            self.assertIn("big round butt", narrow["i4"]["inset"]["inputs"]["text"])
            repeat = outfit.cases("crosscheck")
            self.assertEqual(repeat["u3repeat"], halves["u3"])
            self.assertEqual(repeat["z707"], repeat["zrepeat"])
            variants = outfit.cases("separatewords")
            blank = outfit.cases("splitcontrol")["u0"]
            self.assertEqual(blank["lower"], blank["inset"])
            self.assertEqual(blank["lower"], halves["u3"]["inset"])
            self.assertEqual(dict(variants["u5"], lower=blank["lower"]), blank)
            for name, g in variants.items():
                self.assertEqual(g["positive"], halves["u3"]["positive"])
                self.assertEqual(g["zone4"]["inputs"]["destination"], ["canvas", 0])
                self.assertEqual(g["masked"]["inputs"]["mask"], ["zone6", 0])
                self.assertEqual(g["pelvis"]["inputs"]["mask"], ["zone3", 0])
                self.assertEqual(g["sampler"]["inputs"]["positive"], ["paired", 0])
                same = "lower" if name == "u7" else "inset"
                self.assertEqual(g[same], halves["u3"]["inset"])
                self.assertNotEqual(g["lower"], g["inset"])
            pilots = outfit.cases("tiltpilot")
            plain = outfit.cases("tiltplain")
            maps = outfit.cases("depthpilot")
            full = outfit.cases("tencheck")
            seed = outfit.cases("seedprobe")
            self.assertEqual(len(seed), 20)
            for name, g in seed.items():
                save = outfit.node("SaveImage", filename_prefix="sample")
                fit_repeat.matched(
                    dict(full[name[:3] + "0" + name[4:]], save=save),
                    dict(g, save=save),
                    seed_change=True,
                )
            self.assertEqual(set(outfit.cases("paintcheck")), {"dtp1"})
            self.assertEqual(len(outfit.cases("paintpilot")), 7)
            torso = outfit.cases("torsoonly")
            self.assertEqual(len(torso), 8)
            words = outfit.cases("fixedwords")
            self.assertEqual(len(words), 6)
            for key, (sentence, cameras) in fit_depth.WORDS.items():
                for camera in cameras:
                    g = words["dtword" + key + camera]
                    ph = g["positive"]["inputs"]
                    self.assertEqual(ph["text"].count(sentence), 1)
                    ph["text"] = ph["text"].replace(sentence + " ", "")
                    self.assertEqual(g, full["dta0" + camera])
            for name, g in {**outfit.cases("seatonly"), **torso}.items():
                view = next(v for v in ("front", "rightquarter", "right") if name.endswith(v))
                base = full["dta0" + view]
                self.assertNotEqual(g["guide"], base["guide"])
                self.assertEqual(dict(g, guide=base["guide"]), base)
            light = outfit.cases("barelight")
            self.assertEqual(len(light), 6)
            self.assertEqual(light["dtm5"]["negative"]["inputs"]["text"], fit_bare.AVOID)
            self.assertEqual(light["dtm5"]["positive"], light["dtm6"]["positive"])
            self.assertEqual(light["dtm5"]["guide"], light["dtm6"]["guide"])
            self.assertNotEqual(light["dtm5"]["depth"], light["dtm6"]["depth"])
            self.assertEqual(len(full), 40)
            for identity, age in (("a", "twenty-two"), ("b", "thirty-six")):
                for view in fit_depth.TEN:
                    first = full["dt" + identity + "0" + view]
                    self.assertEqual(first, full["dt" + identity + "1" + view])
                    self.assertIn(age, first["positive"]["inputs"]["text"])
                    self.assertIn("opaque", first["positive"]["inputs"]["text"].lower())
                    self.assertEqual(first["sampler"]["inputs"]["cfg"], 1.0)
                    self.assertEqual(
                        view.startswith("low"),
                        "gentle" in first["guide"]["inputs"]["image"],
                    )
                    self.assertNotIn("pose", first)
                    self.assertIn("depth", first)
                    self.assertEqual(first["sampler"]["inputs"]["seed"], 707)
                    self.assertEqual(
                        "freeform" in first["guide"]["inputs"]["image"], identity == "a"
                    )
            for name, g in pilots.items():
                view = name[2:]
                self.assertIn(
                    fit_angles.ANGLES[view], g["positive"]["inputs"]["prompt"]
                )
                ref = plain["cp" + view]
                projected = maps["dt" + view]
                self.assertEqual(
                    projected["guide"]["inputs"]["image"],
                    "studyfitdepth" + view + "768.png",
                )
                self.assertEqual(
                    projected["depth"]["inputs"]["lora_name"], fit_depth.MODEL
                )
                self.assertEqual(projected["positive"], ref["positive"])
                self.assertEqual(projected["negative"], ref["negative"])
                self.assertEqual(projected["sampler"]["inputs"]["model"], ["apply", 0])
                self.assertEqual(
                    g["guide"]["inputs"]["image"],
                    "studyfitopenstill" + view + "768.png",
                )
                self.assertNotIn("guide", ref)
                self.assertNotIn("pose", ref)
                self.assertEqual(g["latent"], ref["latent"])
                self.assertEqual(g["pose"]["inputs"]["lora_name"], outfit.POSE)
                for key in ("positive", "negative"):
                    self.assertEqual(
                        g[key]["inputs"]["prompt"], ref[key]["inputs"]["text"]
                    )
                for word in ("teal", "mid-thigh bike shorts", "twenty-two", "Opaque"):
                    self.assertIn(word, ref["positive"]["inputs"]["text"])
            self.assertEqual(variants["u6"]["lower"], variants["u7"]["inset"])
            self.assertEqual(repeat["z707"]["positive"], repeat["zbase"]["positive"])
            for key in ["positive", "inset"]:
                identity = repeat["z707"][key]["inputs"]["text"]
                self.assertIn("thirty-six", identity)
                self.assertNotIn("Irish", identity)
                self.assertNotIn("copper", identity)
            for key, source in [("u3708", "u3repeat"), ("z708", "z707")]:
                self.assertEqual(repeat[key]["sampler"]["inputs"]["seed"], 708)
                repeat[key]["sampler"]["inputs"]["seed"] = 707
                self.assertEqual(repeat[key], repeat[source])
            for graph in [*repeat.values(), *narrow.values(), *variants.values()]:
                for v in graph.values():
                    self.assertNotIn(
                        v.get("class_type"),
                        [
                            "LatentCut",
                            "LatentUpscale",
                            "LatentCompositeMasked",
                            "LoadImage",
                            "LoraLoaderModelOnly",
                        ],
                    )

    def test_repeat_only_accepts_filename_and_declared_seed_changes(self):
        a = dict(
            save=outfit.node("SaveImage", filename_prefix="a", images=["decode", 0]),
            sampler=outfit.node("KSampler", seed=707, cfg=1.5),
            text="original",
        )
        b = dict(
            a, save=outfit.node("SaveImage", filename_prefix="b", images=["decode", 0])
        )
        fit_repeat.matched(a, b)
        with self.assertRaises(ValueError):
            fit_repeat.matched(a, dict(b, text="other"))
        with self.assertRaises(ValueError):
            fit_repeat.matched(a, b, seed_change=True)
        c = dict(b, sampler=outfit.node("KSampler", seed=708, cfg=1.5))
        fit_repeat.matched(a, c, seed_change=True)
        with self.assertRaises(ValueError):
            fit_repeat.matched(a, c)
        with self.assertRaises(ValueError):
            fit_repeat.matched(
                a, dict(b, sampler=outfit.node("KSampler", seed=707, cfg=1.0))
            )

    def test_four_view_zoom_keeps_all_panels_and_centres_the_profile(self):
        for w, h in [(1344, 768), (1792, 1024)]:
            regions = fit_pack.four_view_focus([w, h])
            self.assertGreater(regions["Fit"][2], w)
            self.assertEqual(regions["Face"][0], w / 8)
            self.assertEqual(regions["Torso"][0], 3 * w / 8)
            self.assertEqual(regions["Hips"][0], 5 * w / 8)
        with self.assertRaises(ValueError):
            fit_pack.four_view_focus([768, 1344])

    def test_contour_is_in_the_noisy_field_before_sampling_resumes(self):
        with patch.object(
            outfit,
            "a1",
            return_value={k: {} for k in ("base", "clip", "vae", "decode", "save")},
        ):
            graph = contour(outfit.figure("ample"), 4, 1, long=True)
            self.assertEqual(graph["early"]["inputs"]["end_at_step"], 4)
            self.assertEqual(graph["sampler"]["inputs"]["start_at_step"], 4)
            self.assertEqual(graph["sampler"]["inputs"]["add_noise"], "disable")
            self.assertEqual(graph["sampler"]["inputs"]["latent_image"], ["waist", 0])
            self.assertEqual(graph["hips"]["inputs"]["destination"], ["stride", 0])
            self.assertEqual(graph["waist"]["class_type"], "LatentCompositeMasked")
            with self.assertRaises(ValueError):
                contour(outfit.diagonal(), 4, 1)

    def test_pose_error_excludes_unseen_joints(self):
        observed = np.zeros((33, 3))
        target = np.zeros((18, 3))
        self.assertIsNone(outfit_review.pose_error(observed, target, 1000)["mean"])
        observed[11] = [3, 4, 0.9]
        observed[12] = [200, 30, 0.1]
        self.assertEqual(
            outfit_review.pose_error(observed, target, 1000),
            dict(observed=1, mean=0.5, max=0.5),
        )


class TextOnly(unittest.TestCase):
    def test_selected_smile_controls_change_only_requested_words(self):
        body = "Freckles, " + variation.ORIGINAL + ". A hint of a smile."
        g = {
            "initial": {"inputs": {"text": "Tilted head"}},
            "change": {"inputs": {"text": "Rosebud lips."}},
            "positive": {"inputs": {"text": body + variation.DIMPLE}},
            "negative": {"inputs": {"text": "Out of focus."}},
            "sampler": {"inputs": {"noise_seed": 707}},
        }
        with patch.object(variation, "parent", return_value=g):
            batch = variation.cases("cheek")
        self.assertEqual(len(batch), 13)
        self.assertEqual(batch["plain"]["positive"]["inputs"]["text"], body)
        self.assertEqual(
            batch["control"]["positive"]["inputs"]["text"], body + variation.DIMPLE
        )
        self.assertEqual(
            batch["gleam"]["positive"]["inputs"]["text"],
            batch["light01"]["positive"]["inputs"]["text"] + variation.DIMPLE,
        )
        for variant in batch.values():
            self.assertEqual(variant.keys(), g.keys())
            for name in ("initial", "change", "sampler"):
                self.assertEqual(g[name], variant[name])
            self.assertEqual(variant["positive"]["inputs"]["text"].count("emerald"), 1)
        with self.assertRaises(ValueError):
            variation.cheek(batch["plain"])

    def test_eye_readings_ignore_dark_line_on_cheek(self):
        src = np.full((450, 360, 3), 130, np.uint8)
        src[175:186, 98:119] = 90
        src[175:186, 242:263] = 100
        ref = eye_review.checks(src)
        self.assertLess(ref["irisLeft"], ref["irisRight"])
        self.assertEqual(ref["groove"], 0)
        src[315:335, 71:76] = 60
        after = eye_review.checks(src)
        self.assertGreater(after["groove"], 12)
        self.assertEqual(after["iris"], ref["iris"])
        self.assertEqual(after["skin"], ref["skin"])
        with self.assertRaises(ValueError):
            eye_review.checks(src[:220])

    def test_strong_lip_prompts_keep_the_colour_and_seed(self):
        middle = "She is smiling warmly with her lips closed, her eyes soft and kind."
        colours = "clear emerald-green irises, tousled vivid copper-red hair"
        end = "natural light green eyes and a gentle closed smile. Her left cheek dimples."
        baseline = {
            "initial": {"inputs": {"text": smile.SHAPE + ". " + smile.SMILE}},
            "change": {"inputs": {"text": middle}},
            "positive": {"inputs": {"text": f"{colours}, {smile.MID_LIPS}, {end}"}},
            "negative": {"inputs": {"text": "illustration"}},
            "sampler": {"inputs": {"noise_seed": 707, "cfg": 1.4}},
        }
        with patch.object(
            smile, "source", side_effect=lambda: json.loads(json.dumps(baseline))
        ):
            bold, relaxed = smile.bold(), smile.relaxed()
        self.assertEqual((len(bold), len(relaxed)), (20, 12))
        for g in [*bold.values(), *relaxed.values()]:
            self.assertEqual(set(g), set(baseline))
            self.assertEqual(g["sampler"]["inputs"]["noise_seed"], 707)
            final = g["positive"]["inputs"]["text"]
            self.assertIn(colours, final)
            self.assertEqual(final.count("emerald"), 1)
            self.assertNotIn("gentle closed smile", final)
        self.assertEqual(bold["bothbold5"]["initial"], baseline["initial"])
        self.assertEqual(relaxed["fixedlip4"]["initial"], baseline["initial"])
        for g in relaxed.values():
            self.assertNotIn("smiling warmly", g["change"]["inputs"]["text"])
        for key in ("initial", "change"):
            self.assertEqual(
                relaxed["entirelip3"][key], relaxed["entirelip3"]["positive"]
            )

    def test_paired_guidance_changes_only_negatives_and_strengths(self):
        codes = ("initial", "change", "positive")
        words = (smile.SHAPE, smile.MID_LIPS, smile.MID_LIPS)
        original = {k: {"inputs": {"text": v}} for k, v in zip(codes, words)}
        g = json.loads(json.dumps(original))
        for key in ("early", "continued", "sampler"):
            g[key] = {"inputs": {"negative": ["zero", 0], "cfg": 1.0}}
        smile.counter(g, early=1.6, middle=2.4)
        self.assertEqual({k: g[k] for k in codes}, original)
        self.assertEqual(g["sampler"]["inputs"], {"negative": ["zero", 0], "cfg": 1.0})
        for key in ("early", "continued"):
            negative, _ = g[key]["inputs"]["negative"]
            self.assertIn("thin", g[negative]["inputs"]["text"])
        self.assertEqual(g["continued"]["inputs"]["cfg"], 2.4)

    def test_face_comparison_excludes_only_the_mouth(self):
        baseline = np.zeros((25, 2))
        p = baseline.copy()
        p[-4:] = 0.2
        ref = dict(face=dict(points=baseline))
        trial = dict(
            face=dict(points=p),
            change=0.1,
            ciara=0.2,
            roll=10,
            lips=dict(top=17, bottom=25, height=42, width=120, gap=0),
            iris=dict(primary_g_minus_r=3),
            peaks={"5": 32},
        )
        values = smile_review.geometry(trial, ref)
        self.assertEqual(values[0], 0)
        self.assertEqual(values[9], 0.35)
        p[-5, 0] = 0.21
        self.assertEqual(smile_review.geometry(trial, ref)[0], 0.01)

    def test_smile_openings_touch_only_the_first_prompt(self):
        baseline = {
            "initial": {
                "inputs": {"text": "Face, " + smile.SHAPE + ". " + smile.SMILE}
            },
            "change": {"inputs": {"text": "A8 middle"}},
            "positive": {"inputs": {"text": "Final copper hair and emerald eyes"}},
            "sampler": {"inputs": {"noise_seed": 707}},
        }
        with patch.object(smile, "source", return_value=baseline):
            choices = smile.opening()
        self.assertEqual(len(choices), 25)
        self.assertEqual(choices["control"], baseline)
        for g in choices.values():
            for k in ("change", "positive", "sampler"):
                self.assertEqual(g[k], baseline[k])
        self.assertIn(smile.SOFT, choices["soft"]["initial"]["inputs"]["text"])
        self.assertIn(smile.SMILE, choices["control"]["initial"]["inputs"]["text"])
        with self.assertRaises(ValueError):
            smile.lead({"initial": {"inputs": {"text": "Different starting point"}}})

    def test_local_lip_control_keeps_noise_and_restores_sampling(self):
        for at, amount in ((5, 1), (6, 2), (7, 3)):
            g = casting.build("A small test portrait")
            g["early"] = prompt_stage.advance("positive", "negative", 707, 0, 1, 1)
            g["continued"] = prompt_stage.advance("positive", "negative", 707, 1, 5, 1)
            g["sampler"] = prompt_stage.advance("positive", "negative", 707, 5, 8, 1)
            g["sampler"]["inputs"]["latent_image"] = ["continued", 0]
            tint_detail.volume(g, amount, stop=at, narrow=at == 6)
            tint.validate(g)
            resized = g["form"]["inputs"]
            blend = g["lips"]["inputs"]
            self.assertEqual(resized["height"], 128 + 16 * amount)
            self.assertEqual(blend["x"] + resized["width"] // 2, 376)
            self.assertEqual(blend["y"] + resized["height"] // 2, 528)
            self.assertEqual(g["fieldx"]["inputs"]["samples"], blend["destination"])
            resume = g["sampler"]["inputs"]
            self.assertEqual(resume["latent_image"], ["lips", 0])
            self.assertEqual(resume["start_at_step"], at)
            self.assertEqual(resume["add_noise"], "disable")
            self.assertEqual(g[blend["destination"][0]]["inputs"]["end_at_step"], at)
            g["input"] = dict(class_type="LoadImage", inputs={})
            with self.assertRaises(ValueError):
                tint.validate(g)

    def test_tint_changes_only_requested_words(self):
        desc = (
            "Natural auburn red hair, electric green eyes, full lips. "
            "The smile and cheek dimple stay in place."
        )
        expected = (
            "Naturally vivid ginger-red hair, electric green eyes, full lips. "
            "The smile and cheek dimple stay in place."
        )
        self.assertEqual(tint.words(desc, "ciara", "h", 1), expected)
        final = "crisp green irises, soft light green eyes, full rose-pink lips, tousled auburn hair"
        self.assertEqual(
            tint.words(final, "positive", "e", 0),
            "crisp clear grass-green irises, clear grass-green eyes, full rose-pink lips, tousled auburn hair",
        )
        with self.assertRaises(ValueError):
            tint.words("unspecified", "positive", "h", 1)

    def test_lip_reading_is_independent_of_opening_and_tilt(self):
        p = np.zeros((478, 2))
        p[473] = [144, 0]
        p[[37, 0, 267], 1] = 5
        p[[82, 13, 312], 1] = 13
        p[[87, 14, 317], 1] = 16
        p[[84, 17, 314], 1] = 27
        p[291] = [100, 0]
        expected = dict(height=19, top=8, bottom=11, gap=3, width=100)
        self.assertEqual(tint_review.lip(p), expected)
        self.assertEqual(
            tint_review.lip(p @ np.array([[0, 2], [-2, 0]]) + 20), expected
        )
        p[[87, 14, 317, 84, 17, 314], 1] += 6
        self.assertEqual(tint_review.lip(p), dict(expected, gap=9))

    def test_eye_readings_use_signed_values_and_the_same_two_rings(self):
        a = np.zeros((450, 360, 3), dtype=np.uint8)
        a[:, :180] = [95, 80, 57]
        a[:, 180:] = [60, 84, 55]
        a[180, [108, 252]] = [20, 15, 15]
        result = shortlist.eyes(a)
        for key in ("primary", "inner", "outer"):
            self.assertEqual(result[key + "_L"], -15.0)
            self.assertEqual(result[key + "_R"], 24.0)
            self.assertEqual(result[key + "_g_minus_r"], 4.5)
        with self.assertRaises(ValueError):
            shortlist.eyes(a[:-1])

    def test_shortlist_text_explains_the_continuous_schedule(self):
        sam = dict(
            steps=8,
            seed=707,
            sampler_name="euler",
            scheduler="simple",
            cfg=1,
            positive=["pos", 0],
            negative=["neg", 0],
        )
        g = {
            "sampler": {"inputs": sam},
            "pos": {"inputs": {"text": "portrait"}},
            "neg": {"inputs": {}},
        }
        self.assertIn("Steps 1 to 8, guidance 1", shortlist.describe(g))
        g["early"] = {"inputs": dict(sam, end_at_step=3)}
        sam.update(start_at_step=3)
        with self.assertRaises(ValueError):
            shortlist.describe(g)
        sam.update(add_noise="disable")
        self.assertIn("Steps 4 to 8", shortlist.describe(g))
        sam.update(start_at_step=4)
        with self.assertRaises(ValueError):
            shortlist.describe(g)

    def test_isolated_sources_and_small_cameras(self):
        groups = seed_plan.staged()
        self.assertEqual(sum(map(len, groups.values())), 49)
        examples = seed_plan.full(dict(portrait="model", figure="figure"))
        self.assertEqual(sum(map(len, examples.values())), 80)
        for group, run in examples.items():
            for name, g in run.items():
                inputs = [
                    n["inputs"]["image"]
                    for n in g.values()
                    if n["class_type"] == "LoadImage"
                ]
                build = "slim" if group[3] == "b" else "fit"
                self.assertTrue(all(build in i for i in inputs))
                self.assertEqual(g["sampler"]["inputs"]["steps"], 8)
                self.assertEqual(g["adapter"]["inputs"]["lora_name"], camera.LORA)
                self.assertTrue(name.startswith(group))
        with self.assertRaises(ValueError):
            seed_plan.frame("front", True, "slim", "photo", 0.39)
        with self.assertRaises(ValueError):
            seed_guide.render("rear", True, "fit", 1600)
        with (
            self.assertRaises(RuntimeError),
            patch.dict("os.environ", {"THRUM_OFFLINE": "1"}),
        ):
            timed_rental.main("create")

    def test_shape_uses_distinct_hips_and_unchanged_hand(self):
        points = np.array([[1.52, 0, 0.1], [4.0, 2.0, 0.7], [0.25, 7.284, 1.3]])
        fit = seed_guide.shape(points, "fit")
        slim = seed_guide.shape(points, "slim")
        self.assertGreater(fit[0, 0], slim[0, 0] * 1.12)
        np.testing.assert_array_equal(fit[1], slim[1])
        self.assertEqual(fit[2, 1], points[2, 1])

    def test_splits_share_noise_and_retain_the_whole_trajectory(self):
        examples = {**prompt_stage.switches(), **prompt_stage.hair()}
        self.assertEqual(len(examples), 28)
        for g in examples.values():
            self.assertEqual(g["latent"]["class_type"], "EmptyLatentImage")
            self.assertEqual(
                g["latent"]["inputs"], dict(width=768, height=960, batch_size=1)
            )
            self.assertEqual(g["sampler"]["inputs"]["model"], ["base", 0])
            self.assertFalse(
                any(
                    "LoadImage" in n["class_type"] or "Lora" in n["class_type"]
                    for n in g.values()
                )
            )
            if "early" in g:
                a, b = (g[k]["inputs"] for k in ("early", "sampler"))
                self.assertEqual(a["add_noise"], "enable")
                self.assertEqual(b["add_noise"], "disable")
                self.assertEqual(a["return_with_leftover_noise"], "enable")
                self.assertEqual(a["noise_seed"], b["noise_seed"])
                self.assertEqual(a["end_at_step"], b["start_at_step"])
                self.assertEqual(b["end_at_step"], 8)
                self.assertEqual(b["latent_image"], ["early", 0])
        self.assertEqual(examples["equal"], casting.build(casting.PROMPT_O, 606))
        with self.assertRaises(ValueError):
            prompt_stage.trial("e", step=8)


class SmallTurn(unittest.TestCase):
    def test_texture_agreement_keeps_the_sign_and_rejects_empty_data(self):
        rng = np.random.default_rng(42)
        patch = rng.normal(size=(64, 64)).astype(np.float32)
        reference = details.contrast(patch, 0.95)
        use = np.ones(patch.shape, bool)
        self.assertEqual(details.correlation(reference, reference, use), 1.0)
        self.assertEqual(details.correlation(reference, -reference, use), -1.0)
        self.assertIsNone(details.correlation(reference, np.zeros_like(reference), use))
        use[4:] = False
        self.assertEqual(details.correlation(reference, reference, use), 1.0)
        use[3, -1] = False
        self.assertIsNone(details.correlation(reference, reference, use))

    def test_turn_face_uses_the_same_crop_as_the_landmark_check(self):
        xyz = np.array([[0, 7.8, 1.1], [0.2, 7.2, 1.0], [-0.2, 7.2, 1.0]])
        for view in camera.CAMERAS:
            matrix, offset = marks.camera(view, (768, 960))
            np.testing.assert_allclose(
                details.project_at(view, xyz)[:, :2],
                xyz @ matrix.T + offset,
                atol=0.00001,
            )

    def test_fill_boundary_and_cost(self):
        self.assertEqual(fill_run.LIMIT, sum(lighting_plan.COUNTS.values()))
        self.assertEqual(fill_run.LIMIT, 77)
        self.assertEqual(len(lighting_plan.SETTINGS) * len(lighting_plan.PILOTS), 32)
        with patch.dict("os.environ", {"THRUM_OFFLINE": "1"}):
            for action in ("create", "quote", "submit", "terminate"):
                with self.assertRaises(ValueError):
                    fill_run.main(action)
        self.assertLess(fill_run.MAX * (fill_run.RATE + fill_run.DISK) / 60, 0.31)

    def test_fill_guide_uses_only_valid_field(self):
        field = np.full((256, 256), 32768, dtype=np.uint16)
        field[:, :128] -= 8192
        field[65:155, 48:87] = 0
        corr = fill.compensate(field)
        self.assertGreater(float(corr[96, 62]), 0)
        self.assertLess(float(corr[96, 205]), 0)
        self.assertLessEqual(abs(corr).max(), 0.821)
        with self.assertRaises(ValueError):
            fill.compensate(np.zeros_like(field))
        guide = np.full((256, 256, 3), 255, dtype=np.uint8)
        guide[:, :40] = 0
        start = np.full_like(guide, [212, 181, 160])
        start[70:100, 100:130] = [32, 76, 151]
        edit = np.full_like(field, 255, dtype=np.uint8)
        edit[131:150] = 0
        base = dict(guide=guide, edit=edit, start=start)
        equal, m = fill.undercoat(base, corr, 0)
        corrected, mask = fill.undercoat(base, corr, 1.2)
        np.testing.assert_array_equal(m, mask)
        np.testing.assert_array_equal(start, equal)
        np.testing.assert_array_equal(corrected[:, :40], start[:, :40])
        np.testing.assert_array_equal(corrected[131:150], start[131:150])
        np.testing.assert_array_equal(
            corrected[70:100, 100:130], start[70:100, 100:130]
        )
        self.assertFalse(m[:, :40].any())
        wide = fill.exterior(guide, edit)
        np.testing.assert_array_equal(wide[:, 40:], edit[:, 40:])
        self.assertFalse(wide[:, :20].any())
        self.assertTrue(np.all(wide[45, 36:42] == 255))
        self.assertTrue(np.all(np.diff(wide[45, :42].astype(int)) >= 0))
        self.assertTrue(np.all(corrected[95, 65] > start[95, 65]))
        self.assertTrue(np.all(corrected[95, 205] < start[95, 205]))

    def test_archived_text_continues_the_same_noise(self):
        with study_imports():
            trial = experiments.archive_wording("sentinel")["archive"]
        self.assertEqual(len(trial), positions.LIMITS["wording"])
        for g in trial.values():
            self.assertEqual(positions.inputs(g, "wording"), {})
        g = trial[capture.COPPER]
        self.assertEqual(g["positive"]["inputs"]["text"], "sentinel")
        for part in ("Northern Irish", "beautiful", "full pink lips"):
            self.assertIn(part, g["initial"]["inputs"]["text"])
        early = g["early"]["inputs"]
        final = g["sampler"]["inputs"]
        self.assertEqual(early["noise_seed"], 707)
        self.assertEqual(early["end_at_step"], 1)
        self.assertEqual(final["start_at_step"], 1)
        self.assertEqual(final["add_noise"], "disable")
        self.assertEqual(final["latent_image"], ["early", 0])
        self.assertEqual(final["noise_seed"], early["noise_seed"])

    def test_aperture_change_only_relaxes_the_nose(self):
        xyz = np.array(
            [[0, 6.94, 1.3], [0, 6.64, 1.3], [0.305, 7.35, 1.24], [0, 6.94, 0.3]]
        )
        directions = np.ones_like(xyz)
        np.testing.assert_allclose(
            illumination.veil("front", xyz, directions),
            [0.36, 0.11, 0.06, 1],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            illumination.partial_nose("front", xyz, directions),
            [0.74, 0.11, 0.06, 1],
            atol=1e-6,
        )
        self.assertEqual(capture.last_controls("hybrid"), (0.595, True, 0.73, "lid63b"))
        for v in ("rear", "topleft", "topright"):
            np.testing.assert_allclose(illumination.partial_nose(v, xyz, directions), 1)
            self.assertFalse(illumination.field(v, xyz, directions, 0.73)[1].any())

    def test_lighting_cannot_import_pixels_from_excluded_regions(self):
        rgb = np.full((192, 192, 3), [206, 152, 129], dtype=np.uint8)
        mask = np.ones(rgb.shape[:2], dtype=bool)
        mask[24:68, 64:100] = False
        reference, stats = skin.lighting(rgb, mask)
        rgb[~mask] = 0
        sample, actual = skin.lighting(rgb, mask)
        self.assertEqual(stats, actual)
        for key in sample:
            np.testing.assert_array_equal(reference[key], sample[key])
        self.assertEqual(sample["stops"].dtype, np.uint16)
        np.testing.assert_array_equal(sample["stops"] > 0, mask)
        self.assertFalse(sample["skin"][~mask].any())
        with self.assertRaises(ValueError):
            skin.lighting(rgb, ~np.ones_like(mask))

    def test_followup_samples_use_noise_and_text_only(self):
        extra = experiments.follow()
        self.assertEqual(sum(map(len, extra.values())), positions.LIMITS["detail"])
        for controls in extra.values():
            for name, g in controls.items():
                self.assertEqual(positions.inputs(g, "detail"), {})
                if name.startswith("lid"):
                    self.assertEqual(g["clean"]["inputs"]["noise_seed"], 606)
                    self.assertEqual(g["sampler"]["inputs"]["add_noise"], "disable")
        for fake in ("LoadImage", "LoadImageMask", "VAEEncode", "CLIPVisionEncode"):
            altered = dict(
                extra["eyes"]["lid63b"],
                injection=dict(
                    class_type=fake, inputs={"image": "studytrajectoryx.png"}
                ),
            )
            with self.assertRaises(ValueError):
                positions.inputs(altered, "detail")

    def test_back_of_head_has_no_face_or_eye_mask(self):
        xyz = np.array([[0.305, 7.35, 1.24], [0.305, 7.35, 0.24], [0, 6.6, 1.23]])
        directions = np.ones_like(xyz)
        front = illumination.edit("front", xyz, directions)
        np.testing.assert_allclose(front, [0.06, 1, 1], atol=1e-6)
        for v in ("rear", "topleft", "topright"):
            colour, coverage = illumination.field(v, xyz, directions, 0.61)
            np.testing.assert_array_equal(coverage, np.zeros(3))
            np.testing.assert_array_equal(colour, np.tile(seed_guide.BASE, (3, 1)))
            np.testing.assert_array_equal(
                illumination.edit(v, xyz, directions), np.ones(3)
            )
        with self.assertRaises(ValueError):
            illumination.key("elsewhere", "start", 0.61)

    def test_eye_control_and_repeat_evidence(self):
        with patch.object(capture, "anchor", return_value="studytrajectorytest.png"):
            for anchor, k in (("clinic4", "portrait"), ("lid63b", "continuity")):
                groups = capture.pilots(anchor)
                self.assertEqual(sum(map(len, groups.values())), positions.LIMITS[k])
                for n, ctrl in groups.items():
                    g = ctrl[n + "lowright"]
                    self.assertIn(
                        "55 degrees downward", g["positive"]["inputs"]["prompt"]
                    )
                    self.assertEqual(g["adapter"]["inputs"]["lora_name"], camera.LORA)
                    self.assertEqual(
                        g["sampler"]["inputs"]["latent_image"][0],
                        "latent" if n == "plain" else "protect",
                    )
        with self.assertRaises(ValueError):
            capture.choices("unknown")
        row = dict(request="a", inputs={"guide": "a"}, samplerCached=False)
        for other in (
            row,
            dict(row, request="b", samplerCached=True),
            dict(row, request="b", inputs={}),
        ):
            with self.assertRaises(ValueError):
                comparison.pair("a", "b", dict(a=row, b=other))

    def test_text_faces_come_from_noise_in_both_paths(self):
        examples = sections.start()
        self.assertEqual(sum(map(len, examples.values())), positions.LIMITS["trials"])
        for g in examples["latent"].values():
            self.assertFalse(positions.inputs(g, "trials"))
            t = g["sampler"]["inputs"]
            self.assertEqual(t["add_noise"], "disable")
            for name in ("shell", "inside"):
                self.assertEqual(g[name]["inputs"]["latent_image"], ["latent", 0])
                self.assertEqual(g[name]["inputs"]["noise_seed"], t["noise_seed"])
            self.assertEqual(g["inside"]["inputs"]["end_at_step"], t["start_at_step"])
            self.assertEqual(g["mixcrop"]["class_type"], "LatentCut")
            self.assertEqual(g["mixcrop"]["inputs"]["dim"], "y")
            self.assertEqual(g["mixcolumns"]["inputs"]["dim"], "x")
        with self.assertRaises(ValueError):
            sections.insert({}, "mix", "a", "b", (1, 8), (3, 7), (100, 100), 12)
        with self.assertRaises(ValueError):
            sections.blend(8)
        with (
            self.assertRaises(RuntimeError),
            patch.dict("os.environ", {"THRUM_OFFLINE": "1"}),
        ):
            positions.main("create")

    def test_followups_are_raw_and_reproducible(self):
        lights = prompt_stage.flash_trials()
        silhouettes = prompt_stage.silhouette_trials()
        self.assertEqual(len(lights) + len(silhouettes), 16)
        self.assertEqual(
            lights["purecolour"], casting.build(prompt_stage.FLASH_COLOUR, 606)
        )
        for g in [*lights.values(), *silhouettes.values()]:
            self.assertFalse(
                any(
                    n["class_type"].startswith(("LoadImage", "Krea2", "Lora"))
                    for n in g.values()
                )
            )
        self.assertEqual(
            silhouettes["outlinedummy3"]["early"]["inputs"]["end_at_step"], 3
        )

    def test_fixed_width_does_not_count_separate_hand(self):
        m = np.zeros((1152, 768), bool)
        m[:, 310:458] = True
        m[:, 100:181] = True
        widths = seed_geometry.bands(m)
        self.assertEqual(len(widths), 3)
        self.assertEqual({d["width"] for d in widths.values()}, {148})
        m[widths["hip"]["row"], 384] = False
        with self.assertRaises(ValueError):
            seed_geometry.bands(m)
        with self.assertRaises(ValueError):
            seed_geometry.bands(m[:960])

    def test_same_run_or_changed_input_invalidates_replay(self):
        row = dict(request="one", inputs={"guide": "a"}, samplerCached=False)
        for new in (
            row,
            dict(row, request="two", inputs={"guide": "b"}),
            dict(row, request="two", samplerCached=True),
        ):
            with self.assertRaises(ValueError):
                seed_proof.pair("a", "b", dict(a=row, b=new))

    def test_lighting_check_requires_shared_skin(self):
        rgb = np.full((24, 32, 3), 120, "uint8")
        mask = np.ones((24, 32), bool)
        self.assertIsNone(seed_checks.high_frequency(rgb, rgb, mask)["ratio"])
        rgb[:, ::2, 1] = 95
        self.assertEqual(seed_checks.high_frequency(rgb, rgb, mask)["correlation"], 1.0)
        with self.assertRaises(ValueError):
            seed_checks.high_frequency(rgb, rgb, ~mask)
        with self.assertRaises(ValueError):
            seed_checks.guard("front", rgb)


class HistoricalControls(unittest.TestCase):
    def test_variant_precedes_plan_and_framing_precedes_seed(self):
        trial = dict(
            framings=[dict(id="front", w=1024, h=1280, seed=707)],
            seeds=[3],
            variants=[
                dict(id="a"),
                dict(id="b", unet="secondary", strength=0.2, steps=12),
            ],
        )
        a, b = recipes.resolve(trial, "fallback")
        self.assertEqual((a["model"], a["seed"], a["strength"]), ("fallback", 707, 0))
        self.assertEqual((b["model"], b["seed"], b["steps"]), ("secondary", 707, 12))
        trial["unet"] = "override"
        self.assertEqual(
            [x["model"] for x in recipes.resolve(trial, "fallback")],
            ["override", "secondary"],
        )

    def test_only_hair_changes(self):
        d = {"variants": [{"attrs": {"hair": "bob."}}]}
        graph = {"positive": {"inputs": {"text": "A  bob.  end."}}, "seed": 707}
        with patch.object(bob, "source", return_value=d):
            result = bob.exchange(graph, "red.")
            self.assertEqual(
                result, {"positive": {"inputs": {"text": "A  red.  end."}}, "seed": 707}
            )
            self.assertEqual(graph["positive"]["inputs"]["text"], "A  bob.  end.")
            with self.assertRaises(ValueError):
                bob.exchange(result, "red.")

    def test_guide_rejects_double_jaw_only_outside(self):
        a = np.full((640, 512, 3), 174, dtype=np.uint8)
        a[130:430, 110:425] = [218, 157, 126]
        a[442:446, 230:307] = [203, 163, 148]
        g = np.zeros_like(a)
        g[130:430, 110:425, 0] = 1
        out = np.asarray(fitted.outline(Image.fromarray(a), Image.fromarray(g)))
        np.testing.assert_array_equal(out[g.any(2)], a[g.any(2)])
        self.assertTrue((out[442:446, 230:307] == 174).all())
        with self.assertRaises(ValueError):
            fitted.outline(Image.fromarray(a), Image.fromarray(g[:90]))

    def test_rear_has_no_facial_features(self):
        self.assertFalse(headlight.screen((320, 256), []).any())
        terms = [(300, 600, 50, 45, 0), (600, 700, 45, 80, 0), (550, 900, 60, 30, 0)]
        eye, nose, mouth = headlight.screen((320, 256), terms)
        self.assertEqual(eye[120, 60], 1)
        self.assertEqual(nose[140, 120], 1)
        self.assertEqual(mouth[180, 110], 1)
        self.assertEqual(mouth[120, 60], 0)


class CastingControls(unittest.TestCase):
    def test_seed_matrix_reconstructs_all_small_graphs(self):
        requests = {}

        def capture(n, g):
            self.assertNotIn(n, requests)
            g["save"]["inputs"]["filename_prefix"] = n
            casting_checks.exact(n, g)
            requests[n] = g

        with patch.object(casting, "write", capture):
            self.assertEqual(list(casting.full_plan()), list(requests))
        self.assertEqual(len(requests), 78)
        self.assertEqual(sum(n.startswith("barecue") for n in requests), 6)
        self.assertEqual(requests["casto606"]["sampler"]["inputs"]["seed"], 606)

    def test_camera_patch_requires_unoccluded_interior(self):
        rgb = np.full((200, 160, 3), 180, dtype=np.uint8)
        rgb[12:191, 12:149] = [222, 176, 154]
        rgb[150:, 12:149] = [35, 87, 180]
        features = np.zeros((200, 160), dtype=np.uint8)
        features[68:75, 66:88] = 255
        valid = heads.possible(rgb, {"protection": features})
        self.assertFalse(valid[:12].any())
        self.assertFalse(valid[148:].any())
        self.assertFalse(valid[72, 73])
        self.assertTrue(valid[120, 88])

    def test_centred_light_blocks_exclude_edges(self):
        rgb = np.full((200, 160, 3), 146, dtype=np.uint8)
        rgb[:4] = 0
        rgb[-4:] = 255
        valid = np.ones((200, 160), bool)
        self.assertEqual(heads.blocks(rgb, valid)["p05to95"], 0)
        self.assertEqual(heads.blocks(rgb, valid)["blocks"], 6)
        valid[:66] = False
        self.assertEqual(heads.blocks(rgb, valid)["blocks"], 4)
        with self.assertRaises(ValueError):
            heads.blocks(rgb[:58], valid[:58])

    def test_from_noise_rejects_extra_reference_and_seed_change(self):
        trial = casting.build(casting.N)
        trial["save"]["inputs"]["filename_prefix"] = "castn707"
        self.assertEqual(casting_checks.exact("castn707", trial), ("n", 707))
        self.assertEqual(trial["latent"]["class_type"], "EmptyLatentImage")
        self.assertEqual(trial["sampler"]["inputs"]["denoise"], 1)
        self.assertEqual(trial["sampler"]["inputs"]["model"], ["base", 0])
        self.assertEqual(casting.A.replace("beautiful ", "", 1), casting.PLAIN)
        trial["sampler"]["inputs"]["seed"] = 708
        with self.assertRaises(ValueError):
            casting_checks.exact("castn707", trial)
        trial["sampler"]["inputs"]["seed"] = 707
        trial["ref"] = dict(class_type="LoadImage", inputs=dict(image="target.png"))
        with self.assertRaises(ValueError):
            casting_checks.exact("castn707", trial)

    def test_small_cast_batch_count_cannot_accept_a_large_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "castn707.json"
            graph.write_text(json.dumps(casting.build(casting.N)))
            rental.check_batch(root, ["castn707"], 0, low_tests=True)
            with self.assertRaises(ValueError):
                rental.check_batch(root, ["castn707"], 0, low_tests=False)
            graph.write_text(json.dumps(casting.build(casting.N, w=1024)))
            with self.assertRaises(ValueError):
                rental.check_batch(root, ["castn707"], 0, low_tests=True)
            graph.write_text(json.dumps(casting.build(casting.N)))
            (root / "castn707.sent").touch()
            with self.assertRaises(ValueError):
                rental.check_batch(root, ["castn707"], 0, low_tests=True)

    def test_review_rotates_whole_photo_and_removes_only_scale_and_roll(self):
        im = np.zeros((225, 240, 3), dtype=np.uint8)
        im[50, 111] = 255
        im[130, 111] = 255
        f = dict(eyes=[111, 90], axis=[0, 1], pupil=80)
        aligned = casting_checks.level(im, f, 80)
        self.assertEqual(aligned.shape, (250, 200, 3))
        np.testing.assert_array_equal(
            np.argwhere(aligned[:, :, 0] == 255), [[100, 60], [100, 140]]
        )
        self.assertTrue(
            all(r["detailRMS"] == 0 for r in casting_checks.skin(aligned * 0, 80))
        )


class CameraControls(unittest.TestCase):
    def test_selected_landmarks_hold_out_both_steep_views(self):
        rng = np.random.default_rng(22)
        p = {v: marks.camera(v, (1280, 1600)) for v in marks.CHECK}
        xyz = rng.normal(size=(len(manual.LABELS), 3))
        click = {
            v: [
                x.tolist() if slot is not None else None
                for x, slot in zip(xyz @ r.T + t, manual.MARKS["spacing"][v])
            ]
            for v, (r, t) in p.items()
        }
        result = manual.fit(click, p)
        self.assertEqual(result["lowleft"]["maximumPx"], 0)
        self.assertEqual(result["lowright"]["maximumPx"], 0)
        click["lowleft"][1][0] += 11
        result = manual.fit(click, p)
        self.assertEqual(result["lowleft"]["maximumPx"], 11)
        self.assertEqual(result["lowright"]["maximumPx"], 0)

    def test_linear_camera_normals_export_rgb_and_binary_coverage(self):
        n = np.array(
            [[[1.0, 0, 0], [0.0, -1.0, 0.0], [0, 0, 1.0], [0, 0, 0]]], dtype="f"
        )
        mask = np.array([[True, True, True, False]])
        coded = relief.encode16(n, mask)
        self.assertEqual(coded.dtype, np.uint16)
        self.assertEqual(coded[0, 0].tolist(), [65535, 32768, 32768, 65535])
        self.assertEqual(coded[0, 1].tolist(), [32768, 0, 32768, 65535])
        self.assertFalse(coded[0, 3].any())
        with tempfile.TemporaryDirectory() as tmp:
            result = relief.export16(Path(tmp) / "xyz.png", n, mask)
            self.assertLess(result["maxComponentError"], 1.55e-5)
        with self.assertRaises(ValueError):
            relief.encode16(n, np.ones_like(mask))
        with self.assertRaises(ValueError):
            relief.encode16(n, mask.astype("f"))

    def test_locked_camera_and_cropped_origin(self):
        self.assertEqual(len(set(camera.CAMERAS)), 10)
        self.assertEqual(
            [camera.VIEWS[v] for v in camera.CAMERAS[-4:]],
            [(45, -55), (-45, -55), (135, 55), (-135, 55)],
        )
        for v in camera.CAMERAS:
            x, y, a, b = series.native(v)
            _, _, rect = camera.project(v, True)
            self.assertGreaterEqual(y, 0)
            self.assertEqual(b - y, rect[3] - rect[1])
            self.assertEqual(4 * (b - y), 5 * (a - x))
            self.assertLessEqual(b, 8448)
            self.assertLessEqual(a, 5632)
            axes, offset = marks.camera(v, (1280, 1600))
            expected = (
                (camera.project(v, True)[0].project(camera.HEAD)[:2] - [x, y])
                * 1280
                / (a - x)
            )
            np.testing.assert_allclose(
                axes @ camera.HEAD + offset, expected, atol=0.00001
            )
            self.assertAlmostEqual(
                checks.focus(v, 1408)["Face"][0], (x + a) / 8, places=1
            )

    def test_triangulated_landmarks_and_holdout(self):
        rng = np.random.default_rng(17)
        pts = rng.normal(size=(len(marks.POINTS), 3))
        projections = {v: marks.camera(v, (1280, 1600)) for v in marks.CHECK}
        observed = {v: pts @ r.T + t for v, (r, t) in projections.items()}
        for v in observed:
            result, pred = marks.check(projections, observed, v)
            np.testing.assert_allclose(pred, observed[v], atol=1e-6)
            self.assertEqual(result["pixels"], [0, 0])
        observed["lowleft"] += [6.0, 8.0]
        info, _ = marks.check(projections, observed, "lowleft")
        self.assertEqual(info["pixels"], [10, 10])
        self.assertEqual(info["afterTranslation"], [0, 0])

    def test_eyeball_helpers_and_clothed_guide(self):
        xyz, t, n = projector.filled()
        v, faces, _ = camera.mannequin()
        self.assertGreater(len(t), len(faces))
        np.testing.assert_array_equal(xyz[: len(v)], v)
        self.assertTrue(np.all(t[len(faces) :] >= len(v)))
        self.assertTrue(np.isfinite(n).all())
        y = np.array([0.1, 1.0, 2.0, 3.0, 4.0])
        for z in [-1.0, 1.0]:
            self.assertTrue(
                context.costume(np.zeros_like(y), y, np.full_like(y, z)).all()
            )

    def test_measurement_regions_do_not_change_aspect(self):
        with patch.object(
            sensors.bank,
            "read",
            return_value={"regions": {"_face": {"box": [2144, 219, 3503, 2031]}}},
        ):
            for view in camera.CAMERAS:
                crops = sensors.regions(view)
                for key, row in crops.items():
                    a, b, c, d = row["box"]
                    w, h = row["size"]
                    self.assertEqual((c - a) * h, (d - b) * w)
                    self.assertTrue(0 <= a < c <= 5632 and 0 <= b < d <= 8448)
                self.assertEqual(
                    crops["offset"]["box"], [n + 4 for n in crops["head"]["box"]]
                )

    def test_model_selection(self):
        locked = camera.lock()
        checkpoints = [k for k in locked if k.startswith("diffusion_models/")]
        self.assertEqual(
            checkpoints, ["diffusion_models/krea2_turbo_fp8_scaled.safetensors"]
        )
        adapters = [k for k in locked if k.startswith("loras/")]
        self.assertEqual(adapters, ["loras/krea2_anygles_rank32.safetensors"])
        self.assertTrue(all(len(item[1]) == 64 for item in locked.values()))
        additions = set(camera.lock(with_depth=True)) - set(locked)
        self.assertIn("loras/depth-control-lora.safetensors", additions)
        self.assertFalse(any("diffusion_models/" in key for key in additions))

    def test_registered_field_translation_and_fractional_sampling(self):
        source = dict(size=[10, 12], box=[50, 80, 90, 128])
        target = dict(size=[6, 8], box=[56, 88, 80, 120])
        y, x = np.indices((12, 10), dtype="f")
        xy = np.stack((x, y), axis=2)
        field, valid = fields.field_in_window(xy, source, target)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(field, xy[:8, :6] + [1.5, 2.0])
        target["box"] = [42, 80, 66, 112]
        _, valid = fields.field_in_window(xy, source, target)
        self.assertTrue(valid[:, 2:].all())
        self.assertFalse(valid[:, :2].any())
        with self.assertRaises(ValueError):
            fields.field_in_window(xy[1:], source, target)

    def test_surface_direction_agrees_across_camera_rotations(self):
        x = np.random.default_rng(42).normal(size=(43, 3))
        points = correspondence.direction(x)
        for view in camera.CAMERAS:
            rotation = camera.project(view, False)[0].R
            observed = points @ rotation.T
            measured = correspondence.transform(observed, rotation)
            err = correspondence.separation(points, measured)
            np.testing.assert_allclose(err, 0.0, atol=0.00001)
        with self.assertRaises(ValueError):
            correspondence.transform(x, np.diag([1, -1, 1]))
        self.assertEqual(
            correspondence.quantiles(
                np.array([1.0, 4.0, 5.0]), np.array([9.0, 1.0, 1.0])
            )[0],
            1.0,
        )

    def test_offline_transfer_guard(self):
        import os

        with patch.dict(os.environ, THRUM_OFFLINE="1"):
            with self.assertRaisesRegex(RuntimeError, "offline"):
                transfer.main("stage")

    def test_rejects_mixed_field_shapes_and_wrong_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(
                images={
                    "front": dict(
                        sha256="test",
                        regions={"head": dict(tasks=["normal"], size=[8, 10])},
                    )
                },
                models="fixture",
            )

            def put(data):
                np.savez(root / "front.npz", normal_head=data)
                (root / "cameras.json").write_text(json.dumps(spec))
                (root / "front.json").write_text(
                    json.dumps(
                        dict(
                            source="test",
                            models="fixture",
                            sha256=sensors.digest(root / "front.npz"),
                            plan=sensors.digest(root / "cameras.json"),
                        )
                    )
                )

            with patch.object(sensors, "OBS", root):
                a = np.ones((10, 8, 3), dtype="f")
                put(a)
                self.assertEqual(
                    sensors.validate("front", spec, root)["source"], "test"
                )
                for bad in (a[1:], a.astype("d"), a * np.nan):
                    put(bad)
                    with self.assertRaisesRegex(ValueError, "Bad output"):
                        sensors.validate("front", spec, root)
                put(a)
                spec["images"]["front"]["sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "digests"):
                    sensors.validate("front", spec, root)


class ReferenceMethods(unittest.TestCase):
    def test_overlap_distinguishes_matching_and_invented_texture(self):
        rng = np.random.default_rng(42)
        patch = rng.normal(100.0, 1.0, (160, 160)).astype("f")
        alternate = rng.normal(100.0, 1.0, patch.shape).astype("f")
        base = np.full_like(patch, 100)
        keep = np.ones(patch.shape, bool)
        comparison = overlap.sample(patch, patch, base, keep)
        self.assertEqual(comparison["photo"], 1.0)
        self.assertEqual(comparison["differenceRMS"], 0.0)
        self.assertLess(
            abs(overlap.sample(patch, alternate, base, keep)["photo"]), 0.05
        )
        with self.assertRaises(ValueError):
            overlap.sample(patch, alternate, base, ~keep)

    def test_source_and_projection_checks_include_colour_and_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.png"
            target = Image.new("RGB", (4, 3), (100, 80, 60))
            target.save(path)
            cross.require_picture(path, target)
            with self.assertRaises(ValueError):
                cross.require_picture(path, target.convert("L"))
            target.putpixel((1, 2), (100, 81, 60))
            with self.assertRaises(ValueError):
                cross.require_picture(path, target)

    def test_mapped_substitution_rejects_unrelated_runs(self):
        names = ("studymappedcyclefront.png", "studymappedfreshcyclefront.png")

        def replies():
            return [
                ({"inputs": {n: "abc"}}, n, {"start": {"inputs": {"image": n}}})
                for n in names
            ]

        with patch.object(repeat, "execution", side_effect=replies()):
            with self.assertRaisesRegex(ValueError, "mapped"):
                repeat.pair("a", "b", mapped=(names[0], "another.png"))
        with patch.object(repeat, "execution", side_effect=replies()):
            with self.assertRaisesRegex(ValueError, "mapped"):
                repeat.pair("a", "b", allow_swap=True, mapped=names)

    def test_photographic_baseline(self):
        arr = np.random.default_rng(42).integers(50, 201, (1280, 1024), dtype="uint8")
        photo = Image.fromarray(arr)
        for score in optics.frequency(photo, photo).values():
            self.assertEqual(score["extraRMS"], 0.0)
            self.assertEqual(score["shift"], [0, 0])
            self.assertAlmostEqual(score["correlation"], 1.0)
        with self.assertRaises(ValueError):
            optics.frequency(photo.crop((0, 0, 500, 700)), photo)

    def test_mask_and_local_difference(self):
        a = np.full((160, 120, 3), 180, dtype=np.uint8)
        a[17:144, 26:86] = [200, 140, 109]
        self.assertEqual(int(consistency.silhouette(a).sum()), 127 * 60)
        b = a.copy()
        b[50, 38, 1] += 23
        metrics = checks.compare(a, b)
        self.assertEqual(metrics["over8"], 1)
        self.assertEqual(metrics["maximum"], 23)
        self.assertEqual(metrics["silhouetteIoU"], 1.0)
        with self.assertRaises(ValueError):
            checks.compare(a, b[:32])

    def test_cache_and_seed_are_checked(self):
        with patch.object(repeat, "verify", return_value={"samplerCached": True}):
            with self.assertRaisesRegex(ValueError, "reused its samples"):
                repeat.execution("reused")
        base = {"inputs": {"ref": 1}}
        with patch.object(
            repeat,
            "execution",
            side_effect=[(base, "abc", {"seed": 707}), (base, "def", {"seed": 88})],
        ):
            with self.assertRaises(ValueError):
                repeat.pair("a", "b")
        with patch.object(
            repeat, "execution", return_value=(base, "same", {"seed": 707})
        ):
            with self.assertRaises(ValueError):
                repeat.pair("a", "b")

    def test_windows_cover_the_foreground(self):
        mask = np.zeros((2112, 1408), dtype=bool)
        mask[600:940, 450:875] = True
        mask[1110:1300, 650:855] = True
        boxes, coverage = windows.best_cover(mask)
        self.assertEqual(coverage["missed"], 0)
        self.assertEqual(len(boxes), len(set(boxes)))
        self.assertTrue(all(all(i % 32 == 0 for i in r) for r in boxes))
        with self.assertRaises(ValueError):
            windows.best_cover(mask[:100])

    def test_response_filter_protects_the_aperture(self):
        rng = np.random.default_rng(707)
        raw = np.zeros((63, 63, 3), dtype="f")
        raw[:, :, 2] = 1.0
        raw[:, :, 0] = rng.normal(scale=0.02, size=raw.shape[:2])
        keep = np.ones(raw.shape[:2], dtype=bool)
        protected = np.zeros_like(keep)
        protected[26:34, 16:40] = True
        limited, weight = suppress(raw, keep, protected)
        np.testing.assert_array_equal(limited[protected], raw[protected])
        self.assertEqual(weight[protected].max(), 0.0)
        self.assertLess(limited[:, :, 0].std(), raw[:, :, 0].std())

    def test_uniform_surface_and_exclusion(self):
        a = np.full((128, 128, 3), 182, dtype=np.uint8)
        ok = np.full((128, 128), 255, dtype=np.uint8)
        self.assertEqual(catalog.light(a, ok)["p05to95"], 0)
        a[:64, :64] //= 2
        self.assertGreater(catalog.light(a, ok)["p05to95"], 1.0)
        ok[:64, :64] = 0
        self.assertEqual(catalog.light(a, ok)["p05to95"], 0.0)
        self.assertEqual(catalog.light(a, ok)["blocks"], 3)


class Receipts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.start = datetime(2026, 12, 23, tzinfo=timezone.utc)

    def log(self, folder, offset=0, close=True):
        p = self.root / folder
        p.mkdir()
        t = self.start + timedelta(minutes=offset)

        def save(name, data):
            (p / (name + ".json")).write_text(json.dumps(data))

        save("pod", dict(name=folder, id=folder, rate=0.59))
        save(
            "billing",
            dict(
                name=folder,
                cost=0.59,
                status="RUNNING",
                dataCenterId="CA-MTL-1",
                createdAt=t.isoformat(),
                checked=(t + timedelta(minutes=30)).isoformat(),
                stopAt=(t + timedelta(hours=2)).isoformat(),
            ),
        )
        if close:
            save(
                "deleted",
                dict(id=folder, verified=(t + timedelta(hours=1)).isoformat()),
            )

    def test_accounts_for_transfer_and_reserved_time(self):
        self.log("lease")
        self.log("portrait-lease", 65, False)
        data = costs.ledger(self.root)
        self.assertAlmostEqual(data["estimatedUSD"], 0.615 * 1.5)
        self.assertAlmostEqual(data["throughCurrentStopsUSD"], 0.615 * 3)
        with self.assertRaisesRegex(ValueError, "no verified deletion"):
            costs.ledger(self.root, True)

    def test_overlapping_leases_are_rejected(self):
        self.log("lease")
        self.log("portrait-lease", 10)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            costs.ledger(self.root)

    def test_longer_review_does_not_change_any_other_rental(self):
        self.log("lease", close=False)
        bill = self.root / "lease/billing.json"
        row = json.loads(bill.read_bytes())
        row["stopAt"] = (self.start + timedelta(minutes=150)).isoformat()
        bill.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "Time record"):
            costs.ledger(self.root)
        with patch.object(costs, "BASE", self.root):
            folder = self.root / "fitting"
            folder.mkdir()
            (self.root / "lease").rename(folder / "lease")
            self.assertAlmostEqual(costs.ledger(folder)["throughCurrentStopsUSD"], 2.5 * 0.615)

    def test_protects_against_pending_or_changed_receipts(self):
        self.log("lease")
        (self.root / "lease" / "deleted.json").write_text('{"id":"other"}')
        with self.assertRaisesRegex(ValueError, "Unrelated deletion"):
            costs.ledger(self.root)


if __name__ == "__main__":
    unittest.main()
