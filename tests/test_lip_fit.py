import sys
import unittest
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.lip_exposure import line_rows, rows
from harness.visible_mouth import Border, Visible, Surface, largest, MouthCamera


class LipFit(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((81, 79))
        self.y, self.x = y, x
        self.window = (x >= 21) & (x <= 57) & (y >= 26) & (y <= 54)
        self.core = np.arange(30, 40)

    def test_arch_displacement_and_relative_exposure_are_separate(self):
        t = self.window
        for upper in (True, False):
            teeth = t & ((self.y < 34) if upper else (self.y > 45))
            raw = np.roll(teeth, 4, 0)
            live = np.roll(t, 2, 0)
            site, move, size, shift = line_rows(
                t, teeth, live, raw, self.core, 0.25, upper
            )
            np.testing.assert_array_equal(move, 0.5)
            np.testing.assert_array_equal(size, 2.0 if upper else 2.25)
            np.testing.assert_array_equal(shift, 1.0)
            np.testing.assert_array_equal(site, 27 if upper else 57)
            raw[:, self.core[0]] = False
            self.assertTrue(
                np.isnan(line_rows(t, teeth, live, raw, self.core, 0.25, upper)[1][0])
            )

    def test_inward_and_outward_contour_sites(self):
        edge = Border.sample(self.window, 0.22)
        valid = self.window.ravel()
        self.assertTrue(valid[edge.inside].all())
        self.assertFalse(valid[edge.outside].any())
        top = (edge.inside // 79 == 26) & (edge.inside % 79 == 39)
        np.testing.assert_allclose(
            edge.xy[top], [[39 * 0.22, 25.5 * 0.22]], atol=1.0e-6
        )
        np.testing.assert_allclose(edge.axis[top], [[0.0, -1.0]], atol=0.0002)
        other = Border.sample(np.roll(self.window, 3, axis=0), 0.22)
        pair = list(edge.pairs(other))
        self.assertEqual(len(pair), 2)
        for i, n, r, w in pair:
            self.assertTrue((w > 0.0).all())
            self.assertTrue((r[top[i]] < -0.64).any())
        self.assertFalse(
            list(edge.pairs(Border.sample(np.zeros_like(self.window), 0.22)))
        )

    def test_never_pull_skin_behind_rigid_surface(self):
        t = self.window
        depth = t.astype(float)
        pic = Visible(None, None, depth, ~t, {"opening": t, "profile": t, "whole": t})
        self.assertFalse(pic.trace("opening", 0.2)[1].size)
        self.assertFalse(pic.trace("profile", 0.2)[1].size)
        self.assertFalse(pic.trace("whole", 0.2)[1].size)
        pic.z[:] = 0.0
        _, p = pic.trace("opening", 0.2)
        self.assertTrue(len(p))
        self.assertTrue(pic.skin.ravel()[p].all())
        pic.skin[:] = 1
        _, indices = pic.trace("profile", 0.2)
        self.assertTrue(t.ravel()[indices].all())

    def test_left_out_and_grazing_views(self):
        with self.assertRaises(ValueError):
            MouthCamera(SimpleNamespace(split="reserved"), {})
        surf = SimpleNamespace(op=sparse.eye(3))

        def attempt(split, profile=True):
            return rows(
                surf,
                SimpleNamespace(
                    split=split,
                    profile=profile,
                    camera=SimpleNamespace(R=np.ones((3, 3))),
                ),
                {},
                None,
                None,
                np.zeros((3, 3)),
                arches=["lower"],
                scale=1.0,
            )

        with self.assertRaises(ValueError):
            attempt("reserved")
        self.assertFalse(attempt("fit"))
        self.assertFalse(attempt("fit", False))

    def test_reject_empty_mouth_and_bad_topology(self):
        for fill in (0, 1):
            with self.assertRaises(ValueError):
                largest(np.full(self.window.shape, fill, bool), 0.2)
        with self.assertRaises(ValueError):
            Surface(
                np.array([[0, 1, 3]]),
                np.ones(1),
                np.ones(3),
                sparse.eye(3),
                np.ones(3, bool),
            )
        speck = self.window.copy()
        speck[2, 2] = True
        self.assertFalse(largest(speck, 0.2)[2, 2])
