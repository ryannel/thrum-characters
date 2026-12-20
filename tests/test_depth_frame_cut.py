"""Only extrapolate old rays where a camera genuinely stops observing."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from depth.frame_cut import continue_first
from depth.mount import is_cut, compare_crops
from depth.section import Portrait
from tests.test_depth_reconcile import fixture


def cameras(p):
    def as_lens(c):
        return Portrait(c.R, c.scale, c.offset, c.offset[:2], 0.0)

    p.f = as_lens(p.f)
    p.c = as_lens(p.c)
    return dict(first=p.f.record(), second=p.c.record(), markers=[0.1, -0.1])


class FrameTests(unittest.TestCase):
    def test_round_silhouette_does_not_authorise_cut(self):
        y, x = np.indices((81, 81))
        self.assertFalse(is_cut((x - 40) ** 2 + (y - 40) ** 2 <= 30**2, 4))
        shape = (x - 40) ** 2 + (y - 40) ** 2 <= 30**2
        shape[50:] = False
        self.assertTrue(is_cut(shape, 4))
        self.assertFalse(is_cut(np.zeros_like(shape), 4))

    def test_only_the_placement_allowance_continues(self):
        p = fixture()
        cameras(p)
        original = p.q.copy()
        q = p.q.copy()
        self.assertIsNone(continue_first(p, q, p.z))
        p.bgrid[-8:] = False
        reference = p.bgrid.copy()
        cut = continue_first(p, q, p.z)
        self.assertIsNotNone(cut)
        self.assertTrue(cut.aperture(p).bgrid[-1].all())
        np.testing.assert_array_equal(reference, p.bgrid)
        q[p.y > 56, 2] += 20.0
        cut.settle(q)
        self.assertLess(float(abs(q[p.y > 56, 2]).max()), 5.0)
        np.testing.assert_array_equal(q[:, :2], original[:, :2])
        np.testing.assert_array_equal(q[p.y < 42], original[p.y < 42])
        np.testing.assert_array_equal(p.q, original)
        np.testing.assert_array_equal(reference, p.bgrid)

    def test_use_a_camera_only_if_unseen_groups_and_anchors_improve(self):
        p = fixture()
        old = cameras(p)
        first = p.f
        new = dict(
            old,
            first=Portrait(
                first.R, first.scale, first.offset + [0.0, 2.0, 0.0], first.center, 0.0
            ).record(),
            markers=[0.05, -0.05],
        )
        x = np.arange(20.0, 101.0, 4.0)
        m = np.c_[
            x, x * 0 + 25, x - 12, x * 0 + 23, x * 0 + 0.87, x * 0 + 0.42, x * 0, x * 0, x * 0
        ]
        trials = []

        def proposal(p, base, m, cropped):
            self.assertTrue(cropped)
            trials.append(m)
            return new

        with (
            patch("depth.mount.patchpairs", return_value=m),
            patch("depth.mount.constrained_pose", side_effect=proposal),
        ):
            camera, check = compare_crops(p, old, p.z)
            self.assertTrue(check["accepted"])
            self.assertIs(camera, new)
            self.assertEqual(len(trials), 6)
            # Each location is withheld once and included in the final fit.
            self.assertEqual(sum(len(batch) for batch in trials[:5]), 4 * len(trials[-1]))
            new["markers"] = [1.0, -1.0]
            camera, check = compare_crops(p, old, p.z)
            self.assertIs(camera, old)
            self.assertFalse(check["accepted"])
            new["markers"] = [0.05, -0.05]
            new["first"] = dict(old["first"])
            camera, check = compare_crops(p, old, p.z)
            self.assertIs(camera, old)
            self.assertFalse(check["accepted"])


if __name__ == "__main__":
    unittest.main()
