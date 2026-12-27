"""Small offline controls for turning local photographs into reviewable street rows."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from thrum_pipeline.buildings.city import cli
from thrum_pipeline.buildings.city.align import Review
from thrum_pipeline.buildings.city.harbour import (
    continuous,
    datum,
    desk,
    edgegrid,
    plan,
    project,
    retake,
    ruler,
    seams,
    sequence,
    trace,
)
from thrum_pipeline.buildings.city.research import frontage_score
from thrum_pipeline.receipts import sha256_file

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "examples" / "buildings" / "ashwick"


def read(path):
    return json.loads(path.read_text())


class Rectification(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((630, 850, 3), np.uint8)
        self.controls = dict(
            baseline=[[40, 550], [796, 504]],
            projection="perspective",
            frontage=22,
            datum=dict(height=14, top=[[61, 56], [782, 217]]),
        )

    def test_common_height_constrains_ground_too(self):
        plate, cuts, record, flat = datum.rectify(self.image, self.controls, [475])
        self.assertEqual(flat.shape, (23 * 48, 22 * 48, 3))
        pts = np.float64([self.controls["baseline"], self.controls["datum"]["top"]])
        shifted = cv2.perspectiveTransform(pts, np.asarray(record["matrix"]))
        self.assertTrue(
            np.allclose(shifted / 48, [[[0, 23], [22, 23]], [[0, 9], [22, 9]]])
        )
        recovered = cv2.perspectiveTransform(shifted, np.asarray(record["inverse"]))
        self.assertTrue(np.allclose(recovered, pts))
        self.assertEqual(cuts[0], 0)
        self.assertEqual(cuts[-1], plate.span)
        self.assertNotAlmostEqual(cuts[1], (475 - 40) / (796 - 40) * 22, places=1)
        self.assertEqual(datum.rectify(self.image, self.controls, [])[1], [0.0, 22.0])

    def test_bad_controls_rejected(self):
        for changes in (
            dict(projection="cylinder"),
            dict(curve=0.11),
            dict(datum=dict(height=0, top=[[33, 17], [500, 26]])),
            dict(datum=dict(height=5, top=[[100, 600], [781, 620]])),
            dict(datum=dict(height=10, top=[[811, 36], [40, 56]])),
            dict(datum=dict(height=10, top=[[12, -1], [724, 0]])),
            dict(datum=dict(height=10, top=[[700, 526], [724, 495]])),
        ):
            with self.subTest(changes), self.assertRaises(ValueError):
                datum.rectify(self.image, self.controls | changes, [300])
        for marks in ([42], [710, 238], [302, 302], [-1], [800], [np.nan]):
            with self.subTest(marks), self.assertRaises(ValueError):
                datum.rectify(self.image, self.controls, marks)

    def test_stacks_require_correspondence(self):
        images = [self.image, self.image]
        with self.assertRaises(ValueError):
            next(continuous.fit(images, [[3, 3], [2, 2, 2]], [], 48))
        with self.assertRaises(ValueError):
            next(continuous.fit(images, [[3, 3], [3, 2]], [], 48))
        for value in ([], [1, 2], [-1], [2, 2.4], [2, 13], [True, True], [2] * 6):
            with self.subTest(value), self.assertRaises(ValueError):
                edgegrid.house(self.image, value)

    def test_one_match_per_box(self):
        a = np.float64([[2, 2, 4, 8], [2, 2, 4, 8]])
        b = np.float64([[2, 2, 4, 8], [4, 2, 6, 6]])
        self.assertEqual(len(frontage_score.assign(a, b)), 1)
        self.assertFalse(frontage_score.assign(a, np.empty((0, 4))))
        with self.assertRaises(ValueError):
            frontage_score.assign(a, np.float64([[1, 1, 1, 1]]))

    def test_measurement_cannot_support_two_sashes(self):
        pts = trace.observations(
            "H01",
            [[[1.13, 4.35, 0.96, 2.2], [1.84, 4.35, 0.96, 2.2]]],
            None,
            np.array([[1.25, 5.45, 0.96, 2.2, 0.96]]),
        )
        self.assertEqual([p["state"] for p in pts], ["observed", "inferred"])
        self.assertIn("third", trace.weak_front(pts))
        self.assertIsNone(trace.weak_front([pts[0], pts[0], pts[1]]))
        self.assertTrue(trace.weak_front([dict(state="review")]))
        self.assertTrue(trace.weak_front([]))

    def test_non_greedy_party_wall_choice(self):
        peaks = [
            dict(x=x, strength=v, accepted=True)
            for x, v in [(3.9, 0.7), (6.1, 1.0), (8.7, 0.83), (11.8, 0.82)]
        ]
        self.assertEqual(seams.select(peaks, 12.6), [0, 3.9, 8.7, 12.6])
        self.assertEqual(seams.select([], 9), [0, 9])


class TwoViews(unittest.TestCase):
    def test_hypotheses_need_two_neighbours(self):
        plate = project.Plate((0, 690), (960, 690), 20, "flat", 0, 0.5, (0, 0))

        def fit(i, offset=0):
            return dict(
                bounds=[i * 240, 0, (i + 1) * 240, 1104],
                similarity=0.86,
                matrix=[[1, 0, offset], [0, 1, 0], [0, 0, 1]],
            )

        self.assertFalse(sequence.path([[fit(0)], [], [fit(2)]], plate))
        self.assertFalse(sequence.path([[fit(0)], [fit(1, 89)]], plate))
        chain = sequence.path([[fit(0)], [fit(1, 89), fit(1, 1)], [fit(2)]], plate)
        self.assertEqual(list(chain), [0, 1, 2])
        self.assertAlmostEqual(sequence.seam(chain[0], chain[1], plate), 1 / 48)
        self.assertEqual(list(sequence.seeds(np.empty((0, 4)), np.empty((0, 5)))), [])

    def test_foreshortened_and_mirrored_matches_are_rejected(self):
        retake.gate(np.eye(3), 800, 600)
        for matrix in (
            np.diag([-1.0, 1.0, 1.0]),
            np.diag([1.0, 0.04, 1.0]),
            np.array([[1, 0, 0], [0, 1, 0], [0.01, 0, 1.0]]),
        ):
            with self.subTest(matrix), self.assertRaises(Review):
                retake.gate(matrix, 800, 600)

    def test_incremental_support_and_unseen_spans(self):
        layout = dict(
            source_sha256="a",
            lots=[dict(id="H01"), dict(id="H02")],
            cuts=[0, 5, 11],
            openings=[
                dict(lot="H01", level=1, bay=1, state="review"),
                dict(lot="H01", level=1, bay=2, state="observed"),
                dict(lot="H02", level=2, bay=1, state="inferred"),
            ],
        )

        def record(key, index):
            rows = [
                dict(
                    **p,
                    id=desk.address(p),
                    prior=p["state"],
                    usable=p["lot"] == "H01",
                    hit=i in index,
                )
                for i, p in enumerate(layout["openings"])
            ]
            return dict(
                inputs=dict(photo=key),
                observations=rows,
                walls=[dict(id="H01", accepted=True)],
            )

        result = desk.support(layout, [record("b", [0]), record("c", [0, 1])])
        self.assertEqual([v["additional"] for v in result["totals"]["views"]], [1, 1])
        self.assertEqual(result["totals"]["supported_flagged"], 1)
        self.assertEqual(result["priorities"][0]["span_m"], [5, 11])
        self.assertNotIn("matched", layout["openings"][0])
        for records in (
            [record("a", [])],
            [record("b", [0]), record("b", [1])],
            [record("b", [2])],
        ):
            with self.assertRaises(ValueError):
                desk.support(layout, records)
        self.assertNotIn("</script>", desk.safe_json({"note": "</script><img src=a>"}))

    def test_sparse_guide_does_not_move_a_prior_lot(self):
        g = dict(scan="a", cuts=[0, 4, 10], houses={})
        with self.assertRaises(ValueError):
            desk.check_guide(g, dict(scan="b", cuts=g["cuts"], lots=[]))
        with self.assertRaises(ValueError):
            desk.check_guide(g, dict(scan="a", cuts=[0, 3, 10], lots=[]))


class LocalFrontage(unittest.TestCase):
    def test_blocked_build_stops_before_meshing(self):
        parser = cli.frontage_arguments(argparse.ArgumentParser())
        args = parser.parse_args(["rules.json", "test", "--build", "--tiers", "--desk"])
        with (
            patch.object(
                ruler,
                "run",
                return_value=dict(directory="test", issues=[dict(id="H01")]),
            ) as fit,
            patch.object(cli, "execute") as build,
        ):
            with self.assertRaisesRegex(SystemExit, "H01"):
                cli.frontage_execute(args)
            fit.assert_called_once()
            build.assert_not_called()

    def test_gate_does_not_promote_guesses(self):
        layout = read(KIT / "layout.json")
        style = read(KIT / "style.json")
        lots = plan.plans(layout, style)
        self.assertTrue(all(p.georgian and p.top > p.height for p in lots))
        for k, v in (("stoop", 6), ("door", 12)):
            modified = deepcopy(style)
            modified["lots"][0][k] = v
            with self.assertRaises(ValueError):
                plan.plans(layout, modified)
        with self.assertRaises(ValueError):
            plan.plans(layout | dict(issues=["Review"]), style)
        with self.assertRaises(ValueError):
            plan.plans(layout, style | dict(kit="missing"))

    def test_full_fit_without_network_or_weights(self):
        # The source recipe is used only by the evaluation. The fitter sees a
        # single rendered elevation, the ground span, lot cuts and bay counts.
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            with patch.object(ruler, "trace", wraps=trace.trace) as invoke:
                result = ruler.run(KIT / "rules.json", out, desk=True)
                invoke.assert_called_once()
            location = out / "proposed"
            self.assertEqual(result["issues"], [])
            self.assertEqual((result["openings"], result["count"]), (39, 5))
            self.assertTrue((location / "desk/index.html").is_file())
            data = read(location / "layout.json")
            self.assertEqual(len(plan.plans(data, read(location / "style.json"))), 5)
            self.assertEqual(data["source_sha256"], sha256_file(KIT / "elevation.jpg"))
            self.assertIsNone(read(out / "scan/evidence.json")["weights"])
            truth = read(KIT / "layout.json")
            original = []
            for pos, lot in zip(data["cuts"], truth["lots"]):
                original.append(
                    [
                        [60 * (pos + x), 60 * (23 - y - h / 2), 60 * w, 60 * h]
                        for row in lot["floors"]
                        for x, y, w, h in row
                    ]
                )
            labels = out / "labels.json"
            labels.write_text(json.dumps(dict(fronts=original)))
            score = frontage_score.score(
                out / "scan",
                location / "layout.json",
                labels,
                KIT / "elevation.jpg",
                out / "comparison",
            )
            self.assertEqual(score["matched"], 39)
            records = read(out / "comparison/measure.json")
            self.assertGreater(
                np.mean([k["iou"] for k in records["pairs"].values()]), 0.81
            )
            before = sha256_file(location / "layout.json")
            with patch.object(
                edgegrid, "house", side_effect=AssertionError("recomputed observations")
            ):
                ruler.run(KIT / "rules.json", out)
                self.assertEqual(before, sha256_file(location / "layout.json"))
                control = location / "guide.json"
                replay = ruler.run(KIT / "rules.json", out, guide=control)
                self.assertEqual(
                    before, sha256_file(Path(replay["directory"]) / "layout.json")
                )
            guide = read(control)
            guide["decisions"] = {"H01": ""}
            guidefile = out / "invalid.json"
            guidefile.write_text(json.dumps(guide))
            with self.assertRaisesRegex(ValueError, "review note"):
                trace.trace(out / "scan", out / "bad", guidefile)
            guidefile.write_text(json.dumps(dict(scan="unrelated")))
            with self.assertRaisesRegex(ValueError, "does not belong"):
                trace.trace(out / "scan", out / "wrong", guidefile)
            (out / "scan/wall.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "manifest"):
                ruler.run(KIT / "rules.json", out)

    def test_missing_image_rejected_before_projection(self):
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            spec = read(KIT / "rules.json")
            (out / "rules.json").write_text(json.dumps(spec))
            controls = read(KIT / "limits.json")
            (out / "limits.json").write_text(json.dumps(controls))
            (out / "elevation.jpg").write_bytes(b"not the declared file")
            with self.assertRaisesRegex(ValueError, "hash changed"):
                ruler.run(out / "rules.json", out / "study")
            self.assertFalse((out / "study").exists())

    def test_marked_frontage_rejects_empty_edges(self):
        image = np.zeros((23 * 48, 6 * 48, 3), np.uint8)
        control = dict(projection="flat", baseline=[[0, 1104], [288, 1104]], frontage=6)
        plate, cuts, _ = ruler.rectify(image, control, [])
        self.assertEqual(cuts, [0.0, 6.0])
        _, obs = ruler.measure(image, plate, 0, edgegrid.house(image, [2, 2]))
        self.assertFalse(any(o[-1] for o in obs))
        with self.assertRaisesRegex(ValueError, "perspective control|horizontal edges"):
            ruler.perspective(image, plate.start, plate.end, [0, 0])
