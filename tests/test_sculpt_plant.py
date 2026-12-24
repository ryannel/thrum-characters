"""Synthetic fixtures for the support surface, toe correspondences and contact constraints."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import catmull
from harness.orbit import Camera, project as screen
from harness.plant import Equations, derivative, segments
from harness.separation import axes, planes, project
from harness.nails import Proposal, chain, responses, template
from harness.pads import (
    plant_skin,
    contact,
    anchors,
    corrective_envelope,
    perimeter,
    bed_coordinates,
    bed_fit,
)
from soles import join
from distal import pairs
from multires import refinement


class Contact(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]])

    def test_axes(self):
        a = np.array([self.x] * 4)
        b = (
            a
            + np.array([[0, 0, 0.2], [0, 1.3, 0], [0.7, 0.7, 0], [0.1, 0.1, 0]])[
                :, None
            ]
        )
        axis, d = axes(a, b)
        np.testing.assert_allclose(d, [0.2, 0.3, 0.4 / np.sqrt(2), 0.0], atol=1.0e-9)
        np.testing.assert_allclose(np.linalg.norm(axis[:3], axis=1), 1)
        np.testing.assert_allclose(axes(b, a)[1], d)

    def test_active_set(self):
        v = 0.001 * np.vstack([self.x, self.x + [0.2, 0.1, 1.0]])
        t = np.arange(6).reshape(2, 3)
        motion = np.zeros((6, 3, 2))
        motion[:3, 2, 0] = 0.001
        motion[3:, 2, 1] = -0.001
        J, b = planes(v, t, np.array([2, 3]), motion, minimum=0.0002)
        self.assertEqual(len(b), 9)
        x = project(np.ones(2), np.diag([1.0, 2.0]), J, b)
        np.testing.assert_allclose(x, [0.2, 0.6], atol=1.0e-6)
        self.assertTrue(np.all(J @ x >= b - 1.0e-6))
        np.testing.assert_array_equal(project(x, np.eye(2), J, b), x)
        with self.assertRaises(ValueError):
            planes(v, t, np.array([2, 3]), motion, minimum=0.004)

    def test_skin_taper(self):
        names = [s + t for s in ("Left", "Right") for t in ("Leg", "Foot", "ToeBase")]
        v = np.array([[0.1, 0.006, 0.15], [-0.1, 0.004, 0.03], [0.1, 0.15, 0.02]])
        w = np.array(
            [
                [0.25, 0.25, 0.5, 0, 0, 0],
                [0, 0, 0, 0.15, 0.85, 0],
                [0.95, 0.05, 0, 0, 0, 0],
            ]
        )
        out = plant_skin(v, w, names)
        np.testing.assert_allclose(out.sum(1), 1)
        np.testing.assert_array_equal(out[2], w[2])
        np.testing.assert_allclose(out[0, :3], [0, 0.5, 0.5])
        np.testing.assert_allclose(out[1, 3:], [0, 1, 0])
        b = {
            k + "Foot": np.array([[0.0, 0.08, 0], [0, 0.06, 0.12]])
            for k in ("Left", "Right")
        }
        np.testing.assert_allclose(corrective_envelope(v, b), [0, 0, 1])

    def test_free_foot_and_ground(self):
        y = np.linspace(-0.001, 0.01, 201)
        loaded = contact(y, 0, 0.0013, 0.17)
        slope = np.diff(loaded) / np.diff(y)
        self.assertGreaterEqual(slope.min(), 0.17 - 1.0e-8)
        self.assertLessEqual(slope.max(), 1.0 + 1.0e-8)
        self.assertAlmostEqual(loaded[-1], y[-1], places=8)
        self.assertGreater(loaded.min(), 0)
        with self.assertRaises(ValueError):
            contact(y, 0, 0.01, 0)

    def test_articulation_follows_shape(self):
        rng = np.random.default_rng(99)
        a = np.array([0.31, 0.1, 0.11])
        b = np.array([0.3, 0.09, 0.18])
        skel = {}
        for side in ["Left", "Right"]:
            skel[side + "Foot"] = np.stack([a + [0, 0.02, -0.1], a])
            skel[side + "ToeBase"] = np.stack([a, b])
        v = np.vstack([rng.normal(a, 0.013, (90, 3)), rng.normal(b, 0.012, (90, 3))])
        x = v * 0.012
        after = anchors(v, x, skel)
        np.testing.assert_allclose(after["LeftFoot"][1], after["LeftToeBase"][0])
        np.testing.assert_allclose(
            after["RightToeBase"], skel["RightToeBase"] * 1.012, atol=1.0e-6
        )
        np.testing.assert_allclose(skel["RightFoot"][1], a)


class Observation(unittest.TestCase):
    def setUp(self):
        self.v = np.array(
            [[0.12, 0.04, 0.203], [0.085, 0.024, 0.18], [0.106, 0.02, 0.162]]
        )
        self.cam = np.array([0.055, 0.046, 1.042, 37.0, -5.0, 0.4, 0.15])
        self.h = 1.72

    def test_camera_jacobian(self):
        direction = np.array([[1.0, 0.0], [0, 1.0], [0.6, 0.8]])
        d = derivative(self.v, self.cam, self.h, direction)
        eps = 1.0e-6
        for k, r in enumerate(np.eye(3)):
            one, two = [
                screen(self.v[None] + s * eps * r, self.cam[None], self.h)[0][0]
                for s in (-1, 1)
            ]
            numeric = ((two - one) * direction).sum(1) / 2 / eps
            np.testing.assert_allclose(d[:, k], numeric, atol=1.0e-8)

    def test_relative_nails(self):
        ob = object.__new__(Camera)
        ob.height = self.h
        ob.pitch = 0.00043
        ob.centre = np.array([300.0, 500.0])
        ob.name = "oblique"
        observed = ob.metric(ob.raw(self.v, self.cam)[:, :2]) + [0.021, -0.005]
        motion = np.random.default_rng(41).normal(scale=0.003, size=(3, 3, 2))
        records = [
            (ob, self.cam, p, m, t, dict(side="Left", confidence=0.44))
            for p, m, t in zip(self.v, motion, observed)
        ]
        J, rhs, w = pairs(records, np.zeros(2), True)
        np.testing.assert_allclose(rhs, 0, atol=1.0e-10)
        eps = 1.0e-5
        for k, d in enumerate(np.eye(2)):
            lo, hi = [pairs(records, s * d * eps, True)[1] for s in (-1, 1)]
            np.testing.assert_allclose(J[:, k], (lo - hi) / 2 / eps, atol=1.0e-8)
        ob.name = "front"
        self.assertGreater(np.linalg.norm(pairs(records, np.zeros(2), True)[1]), 0.02)
        eq = Equations(2)
        eq.add("row", J, rhs, w, 0.001)
        np.testing.assert_allclose(eq.step(np.zeros(2)), 0, atol=1.0e-9)

    def test_overlap_once(self):
        def tile(offset):
            x = np.tile(np.arange(172), (128, 1)) + offset
            return dict(
                box=np.array([offset, 5, offset + 172, 133]),
                size=np.array([240, 174]),
                rgb=np.repeat(x[..., None], 3, axis=-1).astype("u1"),
                normal=np.tile(np.array([0.0, 0.0, 1.0]), (128, 172, 1)),
            )

        a, b = tile(0), tile(65)
        out = join(a, b)
        np.testing.assert_array_equal(out["rgb"][58, :, 0], np.arange(237))
        np.testing.assert_allclose(out["normal"][:, :, 2], 1.0)
        with self.assertRaises(ValueError):
            join(a, tile(212))

    def test_crescent_and_row(self):
        rng = np.random.default_rng(3)
        y, x = np.mgrid[-116:117, -116:117]
        paint, mask = template(x - 4, y + 3, 36, 17, 0.03)
        sample = (
            paint[..., None] * 21
            + np.array([142.0, 106.0, 91.0])
            + mask[..., None] * [12.0, 18.0, 22.0]
        )
        sample = np.clip(sample + rng.normal(size=sample.shape), 0, 255).astype("u1")
        peaks = responses(
            sample, np.ones_like(x, bool), 0.27, np.array([116.0, 116.0]), 36
        )
        self.assertGreater(peaks[0].certainty, 0.3)
        np.testing.assert_allclose(peaks[0].xy, [120, 113], atol=2.0)
        xy = np.c_[np.arange(5) * 21.0, np.ones(5)]
        sets = [[Proposal(p, 14.0, 8.0, 0, 0.41, 0.42)] for p in xy]
        sets[1].append(Proposal(xy[2], 14.0, 8.0, 0, 0.67, 0.67))
        sets[4] = []
        ordered = chain(sets, xy, 0.41)
        np.testing.assert_array_equal(ordered[1].xy, xy[1])
        self.assertEqual(ordered[4].width, 0)

    def test_nail_bed(self):
        t = np.arange(64) * np.pi / 32
        xy = np.c_[4.0 * np.cos(t), 5.0 * np.sin(t)]
        fit = bed_fit(xy)
        d, u, w = bed_coordinates(xy, fit)
        self.assertLess(np.max(abs(d)), 0.63)
        b = bed_coordinates(np.array([[0.0, 0.0], [4.3, 5.0]]), fit)[0]
        self.assertGreater(b[0], 0)
        self.assertLess(b[1], 0)
        with self.assertRaises(ValueError):
            bed_fit(np.zeros((12, 2)))


class Topology(unittest.TestCase):
    def test_subdivision_mapping(self):
        q = np.array([[0, 1, 2, 3], [1, 4, 5, 2]])
        _, refined = catmull(6, q)
        ids, sub, op = refinement(q, refined, np.arange(4), q[:1])
        np.testing.assert_array_equal(ids[sub], refined[:4])
        self.assertEqual(len(perimeter(sub)), 8)
        self.assertEqual(op.shape, (9, 4))
        with self.assertRaises(ValueError):
            refinement(q, refined, np.arange(4), q[1:])

    def test_lateral_order(self):
        pts = []
        quads = []
        marks = []
        for j in range(5):
            n = len(pts)
            for z in range(0, 37, 3):
                pts.extend([[17.0 * j - 3.0, 0.0, z], [17.0 * j + 3.0, 0.0, z]])
            for i in np.arange(n, n + 24, 2):
                quads.append([i, i + 1, i + 3, i + 2])
            marks.append(np.array([[17.0 * j, 0.0, 0.0], [17.0 * j, 0.0, 34.0]]))
        v, q = np.array(pts), np.array(quads)
        _, label, w = segments(v, q, marks)
        np.testing.assert_array_equal(label.reshape(5, -1)[:, -1], np.arange(5))
        np.testing.assert_allclose(w[v[:, 2] > 26].sum(1), 1.0)
        with self.assertRaises(ValueError):
            segments(v, q, marks[::-1])


if __name__ == "__main__":
    unittest.main()
