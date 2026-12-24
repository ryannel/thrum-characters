"""An analytic albedo carrier with independently generated depth and normals."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.plane import Plane
from inspection.projection import draw
from inspection.measure import Reading
from inspection.markers import norm
from inspection.material import survey, performance, lanes, compatibility


def plane_patch():
    h, w = 240, 300
    y, x = np.indices((h, w))
    plane = Plane(np.array([w * 0.5 - 0.5, h * 0.5 - 0.5]), 0.25, (w, h), 0.25)
    lens = Lens(np.array([w, h]), np.eye(3), np.zeros(3), 4.0, plane.center, 0.0)
    v = np.array(
        [[-50.0, -50.0, 2.0], [50.0, -50.0, 2.0], [50.0, 50.0, 2.0], [-50.0, 50.0, 2.0]]
    )
    t = np.array([[0, 1, 2], [0, 2, 3]])
    q = v * np.array([1.07, 0.95, 1.0]) + [1.2, -1.0, 4.0]
    rng = np.random.default_rng(42)
    a = cv2.GaussianBlur(rng.normal(size=x.shape).astype("f"), (0, 0), 1.14)
    rest = np.uint8(np.clip(123 + 141 * a, 0.0, 255.0))[:, :, None].repeat(3, 2)
    L = np.diag([1.07, 0.95])
    affine = np.c_[L, plane.center - L @ plane.center + [4.8, 4.0]]
    live = cv2.warpAffine(rest, affine, (w, h))
    frames = [draw(lens, plane, p, t, np.array([1, 1])) for p in (v, q)]
    cam = [Reading(z.normal, z.depth, z.part == 1, plane.step) for z in frames]
    # Give each reading a different, arbitrary range origin.
    cam[1].z = cam[1].z + 123.0
    zones = SimpleNamespace(ids=np.ones(x.shape, "u1"), anchor=x < 80)
    pair = SimpleNamespace(
        camera=lens,
        plane=plane,
        regions=zones,
        rest=rest,
        live=live,
        reference=[cam, cam],
    )
    return pair, v, q, t, frames


class Trace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pair, v, q, t, frames = plane_patch()
        cls.ctx = (pair, v, q, t, frames)
        cls.obs = survey(pair, v, t)

    def test_registered_translation_and_strain(self):
        pair, v, q, t, frames = self.ctx
        s = self.obs
        f = performance(pair, s, frames, v, q, t)
        self.assertGreater(f.visible.sum(), 400)
        self.assertLess(
            np.quantile(norm(s.marks.travel - f.motion)[f.visible], 0.95), 0.11
        )
        self.assertLess(abs(s.dz[s.support]).max(), 0.002)
        self.assertLess(abs(f.dz[f.visible]).max(), 0.002)
        counts, comparisons = compatibility({"a": s, "b": s})
        self.assertEqual(len(comparisons["a", "b"].first), 0)
        self.assertFalse(counts["a"].any())
        for name, z, ids, on, visible, obs, model, error in lanes(s, f, counts["a"]):
            if name == "paired":
                self.assertFalse(on.any())
                continue
            use = on & visible
            self.assertTrue(use.any())
            self.assertEqual(len(np.unique(ids[use])), len(ids[use]))
            if name.startswith("lateral"):
                self.assertGreater(np.median(model[use]), 5.0)
            if name.startswith("vertical"):
                self.assertLess(np.median(model[use]), -3.0)
            self.assertLess(np.median(error[use]), 1.2)

    def test_no_credit_for_frozen_or_disappearing_skin(self):
        from dataclasses import replace

        p, v, q, t, frames = self.ctx
        s = self.obs
        stuck = performance(p, s, [frames[0]] * 2, v, v, t)
        self.assertGreater(
            np.median(norm(s.marks.travel - stuck.motion)[stuck.visible]), 1.0
        )
        field = frames[1].part.copy()
        field[:, 130:] = 3
        hidden = replace(frames[1], part=field)
        cut = performance(p, s, [frames[0], hidden], v, q, t)
        self.assertLess(cut.visible.sum(), stuck.visible.sum() * 0.6)
        for k, z, ids, use, visible, *_ in lanes(
            s, cut, np.zeros((len(s.marks.xy), 2), int)
        ):
            if k.startswith("lateral"):
                self.assertFalse(np.any(np.isfinite(cut.stretch[~visible])))

    def test_translation_sensitivity_requires_a_visible_reference(self):
        from inspection.material import differential
        from dataclasses import replace

        p, v, q, t, frames = self.ctx
        s = self.obs
        f = performance(p, s, frames, v, q, t)
        zone = (s.marks.xy[:, 1] > 92).astype(int)
        s = replace(s, basis=replace(s.basis, zone=zone))
        x, y, diag = differential(s, f, 0)
        drift = replace(s, marks=replace(s.marks, travel=s.marks.travel + [4.0, -3.0]))
        a, b, meta = differential(drift, f, 0)
        np.testing.assert_allclose(a, x, atol=2e-6)
        np.testing.assert_allclose(meta["mesh_anchor"], diag["mesh_anchor"])
        np.testing.assert_allclose(
            np.subtract(meta["photo_anchor"], diag["photo_anchor"]),
            [4.0, -3.0],
            atol=2e-6,
        )
        on = f.visible & (zone != 0)
        missing = replace(f, visible=on)
        self.assertIsNone(differential(drift, missing, 0)[0])
        for k, z, ids, u, w, *rest in lanes(
            drift, missing, np.zeros((len(zone), 2), int), 0
        ):
            if k == "relative":
                self.assertFalse(w.any())
            if k == "travel":
                self.assertTrue(w.any())

    def test_flag_conflicting_camera_and_no_support(self):
        p, v, q, t, frames = self.ctx
        s = self.obs
        f = performance(p, s, frames, v, q, t)
        checks = np.ones((len(s.marks.xy), 2), int)
        checks[::2, 0] = 0
        for name, z, ids, on, visible, *_ in lanes(s, f, checks):
            if name == "paired":
                self.assertFalse(on[1::2].any())
                self.assertTrue(on[::2].any())
            if name == "travel":
                self.assertTrue(on[1::2].any())


if __name__ == "__main__":
    unittest.main()
