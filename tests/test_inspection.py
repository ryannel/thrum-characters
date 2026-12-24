import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in (
        "proof/101-alignment",
        "proof/100-cast",
        "proof/83-body",
        "proof/98-sculpt",
        "pipeline",
    )
]

import cv2
from inspection.plane import Plane
from inspection.projection import draw
from inspection.records import Record, compare, signature
from inspection.flow import texture_motion, material, Tracks
from inspection.measure import Reading, field, delta, chord
from inspection.regions import Regions, head_regions
from inspection.score import zones
from harness.stage import Lens


class Calibration(unittest.TestCase):
    def setUp(self):
        self.plane = Plane(np.full(2, 31.5), 0.5, (64, 64), 0.5)
        self.warp = np.eye(2, 3)
        self.lens = Lens(
            np.array([64, 64]), np.eye(3), np.zeros(3), 2.0, self.plane.center, 0.001
        )

    def test_crop_and_truncation(self):
        v = np.arange(4096, dtype=np.float32).reshape(64, 64)
        np.testing.assert_array_equal(self.plane.photo(v, self.warp), v)
        self.warp[0, 2] = 3.0
        with self.assertRaises(ValueError):
            self.plane.photo(v, self.warp)

    def test_point_gauge_and_normal_scale(self):
        z = np.full((64, 64), 0.65)
        g = np.indices(z.shape)[::-1].transpose(1, 2, 0) * 0.0004
        points = np.dstack([g, z])
        n = np.zeros_like(points)
        n[..., 2] = 0.6
        a = field(self.plane, self.warp, (64, 64), n, points)
        b = field(self.plane, self.warp, (64, 64), n * 1.1, points * 1.3)
        np.testing.assert_allclose(a.z, b.z, rtol=1.0e-5)
        self.assertAlmostEqual(a.pitch, 0.0004)
        self.assertAlmostEqual(a.normal[12, 12, 2], 1.0)
        with self.assertRaises(ValueError):
            field(self.plane, self.warp, (64, 64), n, points[:, ::-1])

    def test_depth_and_perspective_visibility(self):
        first = np.array([[-12.0, -12.0, 0.0], [12, -12, 0], [0, 13, 0.0]])
        v = np.vstack([first, first + [0, 0, 15.0]])
        t = np.arange(6).reshape(2, 3)
        part = np.array([5, 1])
        a = draw(self.lens, self.plane, v, t, part)
        self.assertEqual(a.part[32, 32], 1)
        self.assertGreater(a.depth[32, 32], 14.0)
        self.assertTrue((a.part[a.hit < 0] == 0).all())
        tr = Tracks(np.array([[32.0, 32.0]]), None, None, None, None, None)
        q = v.copy()
        q[3:, 0] += 2.0
        b = draw(self.lens, self.plane, q, t, part)
        d, seen = material(self.lens, self.plane, t, a, b, (v, q), tr)
        self.assertTrue(seen[0])
        self.assertAlmostEqual(d[0, 0], 2.0 / 0.985, places=4)
        q[:3, 2] = 30
        c = draw(self.lens, self.plane, q, t, part)
        _, seen = material(self.lens, self.plane, t, a, c, (v, q), tr)
        self.assertFalse(seen[0])

    def test_tracks_ignore_flat_images_recover_translation(self):
        rng = np.random.default_rng(42)
        image = cv2.GaussianBlur(
            rng.integers(30, 220, size=(360, 360, 3), dtype="u1"), (5, 5), 0.92
        )
        flow = texture_motion(image, np.roll(image, (3, -5), axis=(0, 1)), 0.25)
        valid = flow.confidence > 0.34
        self.assertGreater(valid.sum(), 100)
        np.testing.assert_allclose(
            np.median(flow.delta[valid], axis=0), [-1.25, 0.75], atol=0.03
        )
        with self.assertRaises(ValueError):
            texture_motion(image * 0, image * 0, 0.25)


class KnownDeformations(unittest.TestCase):
    def simulate(self, strength=0.0, mirror=1.0, missing=False):
        y, x = np.indices((120, 120))
        anchor = x < 24
        area = (x > 45) & (x < 90) & (y > 25) & (y < 95)
        plane = Plane(np.array([59.5, 59.5]), 0.5, (120, 120), 0.5)
        zoneset = Regions(area.astype(int), ("cheek",), anchor)

        def reading(level, offset=0.0, lost=False):
            u = area * level * np.deg2rad(14.0)
            return Reading(
                np.dstack([np.sin(u), np.zeros_like(u), np.cos(u)]),
                offset + area * (level * 4.0),
                ~area if lost else np.ones_like(area),
                0.5,
            )

        m = delta(
            plane,
            [(reading(0), reading(1, 150)), (reading(0), reading(mirror, -37))],
            (reading(0), reading(strength, 0.0, missing)),
            anchor,
        )
        return zones(zoneset, m, 0.5)["cheek"]

    def test_missing_reversed_excess_and_exact(self):
        for gain, kind in [
            (0.0, "missing"),
            (-1.0, "opposed"),
            (0.4, "weak_motion"),
            (2.0, "excess"),
            (1.0, "close"),
        ]:
            with self.subTest(gain=gain):
                z = self.simulate(gain)
                self.assertEqual(z["range_mm"]["status"], kind)
                self.assertEqual(z["turn_deg"]["status"], kind)
                self.assertAlmostEqual(z["range_mm"]["observed_signed"], 4.0)
                self.assertAlmostEqual(z["turn_deg"]["observed"], 14.0, places=2)

    def test_weak_evidence_and_occlusion(self):
        self.assertEqual(self.simulate(0.0, -1.0)["range_mm"]["status"], "weak")
        self.assertEqual(self.simulate(1.0, missing=True)["status"], "insufficient")

    def test_assignment_invariant_to_scale(self):
        origin = np.array([5, 8, 7.0])
        eyes = origin + np.array([[-32, 67, -11], [32, 67, -11]])
        xyz = (
            np.array([[[35, 38, -8], [-36, 39, -8], [27, 101, -11], [9, -70, -50]]])
            + origin
        )
        for k in (1.0, 0.86):
            zoneset = head_regions(xyz * k, np.ones((1, 4), bool), origin * k, eyes * k)
            self.assertEqual(
                [zoneset.names[i - 1] for i in zoneset.ids[0]],
                ["malar.L", "malar.R", "forehead.L", "neck.L"],
            )


class Comparisons(unittest.TestCase):
    def item(self, error, obs="smile", coverage=1.0):
        book = Record("pilot", "test", "abc", "fit", "face", "01")
        case = book.case("smile", "side", obs)
        book.add(
            case,
            "cheek",
            "turn",
            "inspect",
            "deg",
            error=error,
            tolerance=1.0,
            coverage=coverage,
        )
        return book.result()

    def test_regressions_and_dropped_samples(self):
        a = self.item(3.0)
        self.assertTrue(compare(a, self.item(4.5))["regression"])
        self.assertFalse(compare(a, self.item(2.0))["regression"])
        self.assertTrue(compare(a, self.item(0.4, coverage=0.44))["regression"])
        self.assertTrue(compare(a, dict(self.item(1.0), rows={}))["regression"])

    def test_input_changes_and_holdout_mixing_rejected(self):
        a = self.item(3.0)
        for b in [
            self.item(2.0, "other"),
            dict(a, actor="b"),
            dict(a, split="reserved"),
            dict(a, rules="02"),
        ]:
            with self.assertRaises(ValueError):
                compare(a, b)
        with self.assertRaises(ValueError):
            self.item(float("nan"))
