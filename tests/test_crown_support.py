"""An ordered row. Known seats in two pinholes with no tracked seam points."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.crown_support import (
    slot,
    outline,
    distance,
    candidates,
    compare,
    votes,
    inside,
    support,
)


class Edges(unittest.TestCase):
    def setUp(self):
        self.c = {}
        self.rows = []
        self.center = np.zeros(3)
        self.cover = distance(np.ones((360, 700), bool), 0.125)
        self.affine = np.eye(2, 3, dtype=float)
        self.size = np.array([700.0, 360.0])
        for i, angle in enumerate([0.0, -48.0]):
            r = Rotation.from_euler("Y", angle, degrees=True).as_matrix()
            c = Lens(
                self.size, r, np.zeros(3), 8.0, (self.size - 1.0) * 0.5, 1.0 / 500.0
            )
            self.c[str(i)] = c
            row = {}
            # A different outline for each tooth. The extremal projected
            # corners can come from different 3D vertices.
            for j, h in zip(
                [-2, -1, 1, 2, 3, 4, 5, 6], [-0.6, 0.0, 0.1, 1.9, -0.9, 1.2, 0.25, -0.1]
            ):
                t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
                x = 6.0 * j
                rings = [
                    np.column_stack(
                        [
                            x + 2.35 * np.cos(t),
                            h + 4 * np.sin(t),
                            np.full(200, z - 0.016 * x * x),
                        ]
                    )
                    for z in (-1.9, 0.8)
                ]
                v = c.project(np.vstack(rings))[:, :2]
                mask = np.zeros(self.cover.shape, "B")
                cv2.fillConvexPoly(mask, cv2.convexHull(np.rint(v).astype("i")), 1)
                row[j] = outline(mask.astype(bool), self.affine, self.cover)
            self.rows.append(row)
        self.ranks = [1, 2, 3, 4]

    def match(self):
        return candidates(*self.rows, self.c, self.center, self.ranks)

    def test_midline(self):
        self.assertEqual([slot(n, -2) for n in self.ranks], [-2, -1, 1, 2])
        self.assertEqual(slot(-1, -1), 1)
        self.assertEqual(slot(-3, 1), -4)
        with self.assertRaises(ValueError):
            slot(0, 1)

    def test_shifted_neighbour(self):
        series = self.match()
        for shift in (-2, -1, 1, 2):
            v = compare(series, shift)
            self.assertEqual(v["status"], "measured")
            self.assertLess(v["absolute"][0], 0.13)
            self.assertLess(v["step"][0], 0.19)
            self.assertGreater(v["step"][1], 0.85)
            self.assertEqual(votes([v])["step"]["baseline"], 1)
        point = series[0][1]
        self.assertAlmostEqual(
            point["delta"], point["heights"][0] - point["heights"][1]
        )

    def test_view_wide_translation_can_fool_shape_only(self):
        record = self.match()
        for m in record.values():
            for value in m.values():
                value["delta"] += 3.0
        result = compare(record, 1)
        self.assertGreater(result["absolute"][0], 2.7)
        self.assertLess(result["step"][0], 0.19)

    def test_gap_cannot_be_bridged_or_dropped_in_one_alternative(self):
        del self.rows[1][3]
        row = compare(self.match(), 1)
        self.assertEqual(row["ranks"], [1, 4])
        self.assertFalse(row["pairs"])
        self.assertEqual(row["status"], "insufficient")
        self.assertEqual(votes([row]), {"attempts": 1, "measured": 0})

    def test_occlusion_and_ambiguous_evidence(self):
        r = self.match()
        for i in [1, 2]:
            r[0][i]["weak"] = True
        self.assertEqual(compare(r, -1, strict=True)["status"], "insufficient")
        self.assertEqual(compare(r, -1, lip_only=True)["status"], "measured")
        self.assertEqual(compare(r, -1)["status"], "measured")
        lower = self.cover.copy()
        lower[:] = 0.0
        mask = np.zeros(lower.shape, bool)
        mask[130:200, 204:253] = True
        q = outline(mask, self.affine, self.cover, lower=lower)
        v = support(q, self.rows[1][2], self.c, self.center)
        self.assertTrue(v["weak"])
        self.assertFalse(v["lip_risk"])
        q = outline(mask, self.affine, lower)
        self.assertTrue(support(q, self.rows[1][2], self.c, self.center)["lip_risk"])

    def test_abstain(self):
        with self.assertRaises(ValueError):
            candidates(*self.rows, self.c, self.center, [1, 3, 4])
        with self.assertRaises(ValueError):
            outline(self.cover > 0, self.affine * 0, self.cover)
        self.assertIsNone(outline(self.cover < 0, self.affine, self.cover))
        with self.assertRaises(ValueError):
            compare(self.match(), 0)

    def test_possible_interior_division(self):
        a = np.full((120, 160, 3), 170, np.uint8)
        m = np.zeros(a.shape[:2], bool)
        m[15:80, 22:72] = True
        valid = np.ones_like(m)
        n = np.zeros(a.shape)
        n[..., 2] = 1.0
        sensor = SimpleNamespace(normal=n, valid=valid)

        def trial():
            return inside(a, m, 0.16, [sensor, sensor])

        self.assertFalse(trial()["flag"])
        a[17:75, 40:42] = 135
        self.assertTrue(trial()["flag"])
        self.assertFalse(trial()["both_positive"])
        self.assertIn(trial()["x"], (40, 41))
        n[:, 30:39, 0] = 0.4
        n[:, 42:50, 0] = -0.4
        self.assertTrue(trial()["both_positive"])
        valid[:] = False
        self.assertIsNone(trial())

    def test_partial_angles_and_contradiction(self):
        from inspection.crown_support import assess

        def case(target, trials):
            return dict(
                action="smile",
                view="left",
                target=target,
                summary=dict(screened={-1: votes(trials)}),
            )

        gap = dict(status="insufficient")
        good = dict(status="measured", step=[0.5, 1.0], absolute=[1.0, 2.0])
        bad = dict(good, absolute=[2.0, 1.0])

        def result(a, b):
            return assess({"a": case("front", a), "b": case("low", b)})["smile_left"][
                -1
            ]["status"]

        self.assertEqual(result([gap], [good]), "supported")
        self.assertEqual(result([gap], [good, gap]), "insufficient")
        self.assertEqual(result([bad], [good]), "disputed")
        self.assertEqual(result([gap, bad], [good]), "disputed")
