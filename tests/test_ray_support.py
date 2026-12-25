"""One physical sample in three known bearings. No 3D surface input."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.ray_support import trace, Observation


class Support(unittest.TestCase):
    def setUp(self):
        self.cams = {}
        self.bank = {}
        self.pivot = np.zeros(3)
        self.point = np.array([0.0, 0.0, 4.0])
        for k, r in zip(("a", "b", "c"), (0.0, np.pi / 6, -np.pi / 6)):
            R = Rotation.from_euler("y", r).as_matrix()
            lens = Lens(
                np.array([101, 101]), R, self.pivot, 8.0, np.array([50, 50]), 0.0
            )
            self.cams[k] = lens
            u, v = np.rint(lens.project(self.point)[:2]).astype(int)
            ids = np.zeros((101, 101), int)
            ids[v, u] = -1
            normal = np.zeros((2, 101, 101, 3), float)
            normal[:, v, u] = R[:, 2]
            self.bank[k] = Observation(
                np.eye(2, 3), ids != 0, ids, np.zeros_like(ids, bool), normal
            )

    def test_correct_depth_and_visibility_counts(self):
        d = trace("a", self.bank, self.cams, self.pivot, stride=1)
        p = d.choose()
        self.assertEqual(p.depth.tolist(), [4.0])
        self.assertEqual(p.supporting.tolist(), [[True, True]])
        self.assertEqual(p.span.tolist(), [0.0])
        self.assertEqual(p.segments.tolist(), [1])
        self.bank["b"].ids[:] *= -1
        e = trace("a", self.bank, self.cams, self.pivot, stride=1)
        self.assertTrue(e.material.all(0).any())
        self.assertFalse(e.same.all(0).any())
        self.assertTrue(np.isnan(e.geometric()).all())
        self.assertEqual(e.geometric(identities=False).tolist(), [4.0])
        self.assertFalse(e.choose().valid.any())
        self.assertFalse(e.choose().supporting.any())
        self.assertTrue(np.isnan(e.choose().depth).all())
        self.assertTrue(e.choose(references=1).valid.any())

    def test_nan_reflection_and_back_face(self):
        self.bank["b"].normal[1] *= np.nan
        d = trace("a", self.bank, self.cams, self.pivot, stride=1)
        self.assertTrue(d.same.all(0).any())
        self.assertEqual(d.geometric().tolist(), [4.0])
        self.assertFalse(d.choose().valid.any())
        self.setUp()
        for row in self.bank.values():
            row.normal[:] *= -1
        self.assertFalse(
            trace("a", self.bank, self.cams, self.pivot, stride=1).choose().valid.any()
        )

    def test_voxel_disallowed_by_independent_camera(self):
        mask = np.zeros((101, 101), bool)
        mask[50, 50] = True
        self.bank["d"] = replace(self.bank["a"], void=mask, mask=~mask)
        self.cams["d"] = self.cams["a"]
        d = trace("a", self.bank, self.cams, self.pivot, stride=1)
        self.assertFalse(d.allowed.any())
        self.assertFalse(d.choose().valid.any())

    def test_disjoint_intervals_and_empty_support(self):
        d = trace("a", self.bank, self.cams, self.pivot, stride=1)
        d.cosine.fill(-1.0)
        d.cosine[:, :, [195, 205]] = 1.0
        q = d.choose()
        self.assertEqual(q.segments.tolist(), [2])
        self.assertFalse(q.mid_supported.any())
        self.assertEqual(q.span.tolist(), [2.0])
        self.bank["a"].ids.fill(0)
        q = trace("a", self.bank, self.cams, self.pivot).choose()
        self.assertEqual(len(q.depth), 0)

    def test_registration_order_and_limits(self):
        b = self.bank["b"]
        self.bank["b"] = replace(
            b,
            affine=np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0]]),
            mask=np.roll(b.mask, -3, 1),
            ids=np.roll(b.ids, -3, 1),
            normal=np.roll(b.normal, -3, 2),
        )
        d = trace("a", self.bank, self.cams, self.pivot, stride=1)
        self.assertEqual(d.choose().depth.tolist(), [4.0])
        with self.assertRaises(ValueError):
            replace(b, void=b.mask)
        with self.assertRaises(ValueError):
            replace(b, affine=np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            trace("a", self.bank, self.cams, self.pivot, stride=0)
        with self.assertRaises(ValueError):
            d.choose(references=3)
