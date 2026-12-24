"""Known synthetic camera displacement on three independent neutral fixtures."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.neutral_fields import align
from harness.side_lens import shifted, UpperFace
from inspection.plane import Plane
from inspection.projection import draw
from inspection.measure import Reading
from tests.test_side_lens import view


def scene(seed=102):
    lens = view(72.0)
    rng = np.random.default_rng(seed)
    pivot = lens.origin
    raw = rng.normal(size=(1300, 3))
    pts = pivot + [27.0, 48.0, 40.0] * raw / np.linalg.norm(raw, axis=1, keepdims=True)
    tri = ConvexHull(pts).simplices.copy()
    a, b, c = pts[tri].transpose(1, 0, 2)
    flip = np.einsum("ni,ni->n", np.cross(b - a, c - a), a - pivot) < 0
    tri[flip] = tri[flip, ::-1]
    sel = np.flatnonzero((pts[:, 0] > 3) & (pts[:, 1] > 1520))[:9]
    tag = np.c_[sel, np.r_[np.arange(5, 11), 61, 291, 0], np.ones(9)]
    target = shifted(lens, pivot, np.array([2.4, -2.8, -1.0, 0.75, 1.0, 0.1]))
    pl = Plane((lens.size - 1.0) * 0.5, 0.5, (260, 260), 0.5)
    im = draw(target, pl, pts, tri, np.ones(len(tri), int))
    valid = im.hit >= 0
    marks = np.zeros((300, 2))
    marks[tag[:, 1].astype(int)] = target.project(pts[sel])[:, :2]
    rig = UpperFace(lens, tag, pts, tri, valid, marks, pivot, 0.5, 1480.0)
    reading = Reading(
        im.normal, np.where(valid, im.depth, 0.0).astype(float), valid, 0.5
    )
    return rig, pl, reading, target


class NeutralTest(unittest.TestCase):
    def test_synthetic_shift_and_free_depth_offset(self):
        for seed in (42, 931, 671):
            rig, plane, obs, true = scene(seed)
            x, logs = align(rig, plane, obs)
            y, _ = align(rig, plane, replace(obs, z=obs.z + 87.0))

            def rms(c):
                return np.sqrt(
                    np.mean(
                        (c.project(rig.pts)[:, :2] - true.project(rig.pts)[:, :2]) ** 2
                    )
                )

            self.assertLess(rms(rig.calc(x)), rms(rig.base) * 0.10)
            self.assertLess(rms(rig.calc(y)), rms(rig.base) * 0.10)
            self.assertEqual(len(logs), 9)
            np.testing.assert_allclose(x, y, atol=0.04)

    def test_missing_data_or_crop(self):
        rig, plane, obs, _ = scene()
        self.assertRaises(
            ValueError, align, rig, plane, replace(obs, valid=np.zeros_like(obs.valid))
        )
        self.assertRaises(
            ValueError, align, rig, replace(plane, center=plane.center + 2.0), obs
        )
        self.assertRaises(
            ValueError, align, rig, plane, replace(obs, normal=obs.normal[:, :2])
        )
        self.assertRaises(ValueError, align, rig, plane, obs, depth=-2.0)
        self.assertRaises(ValueError, align, rig, plane, obs, scale=0.0, depth=0.0)


if __name__ == "__main__":
    unittest.main()
