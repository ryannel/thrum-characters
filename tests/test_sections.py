"""Known turns, occlusion and changing evidence in the body comparison."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.sections import Sections, PROFILE, integrate, sag, turn, compare
from inspection.records import Record, compare as revisions


def cylinder(width=130.0, height=70.0, angle=0.0, count=41):
    """Orthographic view of an elliptical tube inclined toward the camera."""
    sine = np.sin(np.deg2rad(angle))
    cosine = np.cos(np.deg2rad(angle))
    u = PROFILE[None, :]
    y = np.linspace(-100.0, 100.0, count)[:, None]
    x = u * width * 0.5 + 0 * y
    yy = y + 0 * x
    z = (height * np.sqrt(1.0 - u**2) + y * sine) / cosine
    sx = height * (u + 0 * y) / (width * 0.5 * cosine * np.sqrt(1.0 - u**2))
    n = np.stack([sx, np.full_like(sx, -sine / cosine), np.ones_like(sx)], axis=-1)
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    w = np.full(count, width)
    a = integrate(z, n, w)
    return Sections(
        np.ones(count, bool),
        np.stack([x, yy], axis=-1),
        w,
        a,
        z[:, len(PROFILE) // 2],
        n[:, 0, 1] / n[:, 0, 2],
        1.0,
    )


def reading(reference, posed, rigid=None):
    if rigid is None:
        rigid = cylinder()
    return compare([[cylinder()] * 5, [reference, reference, reference, posed, rigid]])[
        0
    ]


class SectionsTest(unittest.TestCase):
    def test_signed_slope_and_true_depth(self):
        for tilt in (0.0, -37.0, 53.0):
            s = cylinder(angle=tilt)
            cos = turn(s, np.arange(len(s.valid)))
            np.testing.assert_allclose(cos, np.cos(np.radians(tilt)))
            np.testing.assert_allclose(s.relief[:, 0], s.relief[:, 1], atol=0.045)
            expected = 70.0 * (1.0 - np.sqrt(1.0 - 0.68**2))
            np.testing.assert_allclose(sag(s.relief) * cos, expected, atol=0.04)

    def test_apparent_bulge_is_present_on_rigid_control(self):
        q = cylinder(angle=50.0)
        stats = reading(q, q, q)
        d = stats["rows"]["depth"]
        self.assertGreater(d["observed"], 9.0)
        self.assertEqual(d["target"], 0.0)
        self.assertEqual(d["status"], "close")
        self.assertLess(abs(stats["rows"]["form"]["observed"]), 0.02)

    def test_missed_reversed_and_correct(self):
        full = cylinder(height=105.0)
        for k, r in [
            (cylinder(), "missing"),
            (cylinder(height=48.0), "opposed"),
            (full, "close"),
        ]:
            data = reading(full, k)
            for name in ("depth", "slopes", "form"):
                self.assertEqual(data["rows"][name]["status"], r)
        self.assertEqual(
            reading(cylinder(width=161.0), cylinder())["rows"]["width"]["status"],
            "missing",
        )

    def test_conflict_cannot_train_mesh(self):
        s = cylinder()
        z = s.relief.copy()
        z[:, 0, :11] += 120.0
        z[:, 0, -11:] -= 120.0
        bad = replace(s, relief=z)
        r = reading(bad, s)
        self.assertEqual(r["status"], "weak")
        self.assertEqual(r["source_conflict"], 1.0)
        self.assertIsNone(r["rows"]["depth"]["error"])
        self.assertEqual(r["rows"]["depth"]["raw_error"], 0.0)

    def test_pose_and_hidden_edges(self):
        s = cylinder()
        short = replace(s, valid=np.arange(41) < 11)
        self.assertEqual(reading(s, short)["status"], "insufficient")
        self.assertEqual(compare([[s] * 5, [s] * 5], "rejected")[0]["status"], "weak")
        with self.assertRaises(ValueError):
            compare([[s] * 4, [s] * 5])
        with self.assertRaises(ValueError):
            integrate(np.ones((3, 4)), np.ones((3, 4, 3)), np.ones(3))

    def test_mesh_tilt_must_not_move_reference(self):
        s = cylinder(angle=35.0)
        s.cz[:9] -= 25.0
        clip = replace(s, valid=np.arange(41) > 11)
        a, b = [reading(s, q, s)["rows"]["form"] for q in (clip, s)]
        self.assertEqual(a["observed"], b["observed"])


class PairedRevisions(unittest.TestCase):
    def example(self, samples):
        d = Record("actor", "test", "abc", "fit", "profiles", "test")
        k = d.case("bend", "front", dict(poses="same"))
        d.add(
            k,
            "thigh",
            "rise",
            "close",
            "mm",
            error=float(np.median(list(samples.values()))),
            stations=samples,
        )
        return d.result()

    def change(self, a, b):
        return revisions(self.example(a), self.example(b))["rows"][
            "bend/front/thigh/rise"
        ]

    def test_replacing_half_of_material_is_lost(self):
        a = {str(i): float(i) for i in range(10)}
        b = {str(i): 0.0 for i in range(-5, 5)}
        c = self.change(a, b)
        self.assertEqual(c["change"], "lost")
        self.assertEqual((c["dropped"], c["added"], c["common"]), (5, 5, 5))

    def test_changing_only_membership_cannot_win(self):
        a = {str(i): float(i) for i in range(10)}
        b = {str(i): float(i) for i in range(9)} | {"next": 0.0}
        d = self.change(a, b)
        self.assertEqual(d["change"], "stable")
        self.assertEqual(d["old"], 4.0)
        b["next"] = -1.0
        with self.assertRaises(ValueError):
            self.change(a, b)

    def test_disjoint_samples_never_agree(self):
        d = self.change({"a": 1.0}, {"b": 1.0})
        self.assertEqual(d["change"], "lost")
        self.assertIsNone(d["delta"])
