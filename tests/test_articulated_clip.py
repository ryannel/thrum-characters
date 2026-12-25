"""Motion can fail despite valid keys, and rigid components must stay rigid."""

import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.articulated_clip import rigid, keys, one_hot


class RigidExtraction(unittest.TestCase):
    def setUp(self):
        self.p = np.vstack([np.eye(3), np.zeros(3)]) * 12.0 - [2.0, 3.0, 5.0]
        self.pivot = np.array([5.0, -4.0, 11.0])
        self.parent = np.array([-2.0, 20.0, -3.0])
        self.spin = Rotation.from_euler(
            "y", np.array([[0.0], [95.0], [170.0], [186.0], [210.0]]), degrees=True
        )
        self.t = np.arange(15).reshape(5, 3) * 0.008
        self.y = (
            (self.p - self.pivot) @ self.spin.as_matrix().transpose(0, 2, 1)
            + self.pivot
            + self.t[:, None]
        )

    def test_jaw_has_an_offset_hinge_and_local_translation(self):
        track = rigid(self.p, self.y, self.pivot, self.parent)
        np.testing.assert_allclose(
            track.xyz, self.pivot - self.parent + self.t, atol=1.0e-10
        )
        np.testing.assert_allclose(
            Rotation.from_quat(track.xyzw).as_matrix(),
            self.spin.as_matrix(),
            atol=1.0e-10,
        )
        self.assertTrue(np.all((track.xyzw[1:] * track.xyzw[:-1]).sum(1) > 0.0))
        self.assertLess(float(track.peak.max()), 1.0e-10)

    def test_changing_tooth_separation_fails(self):
        self.y[2, 1, 1] += 0.011
        with self.assertRaisesRegex(ValueError, "Rigid error"):
            rigid(self.p, self.y, self.pivot, self.parent)

    def test_no_reflections_or_degenerate_inputs(self):
        with self.assertRaises(ValueError):
            rigid(self.p, -self.y, self.pivot, self.parent)
        with self.assertRaises(ValueError):
            rigid(np.zeros_like(self.p), self.y, self.pivot, self.parent)
        self.y[0, 2, 2] = np.nan
        with self.assertRaises(ValueError):
            rigid(self.p, self.y, self.pivot, self.parent)


class Interpolation(unittest.TestCase):
    def setUp(self):
        self.y = np.arange(9)[:, None, None] * np.ones((9, 3, 3))
        self.select = np.array([True, True, False])

    def test_between_clear_samples_subdivide_even_without_visible_error(self):
        ids, rows = keys(self.y, 4, self.select, lambda i, j: (i, j) == (0, 4))
        np.testing.assert_array_equal(ids, [0, 2, 4, 8])
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["contact"])

    def test_stop_if_no_more_evaluated_samples(self):
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            keys(self.y, 4, self.select, lambda i, j: True, tolerance=0.03)

    def test_adapt_in_soft_space_keep_registered_endpoints(self):
        self.y[1, -1] += 10.0
        self.y[7, 0, 1] += 0.032
        ids, rows = keys(self.y, 4, self.select, lambda i, j: False, tolerance=0.02)
        np.testing.assert_array_equal(ids, [0, 4, 6, 7, 8])
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[1]["deviation"], 0.032)
        for k in (0, -1, 3, 16):
            with self.assertRaises(ValueError):
                keys(self.y, k, self.select, lambda i, j: False)
        with self.assertRaises(ValueError):
            keys(self.y, 4, self.select, lambda i, j: False, tolerance=0.0)

    def test_repeated_targets_and_rest_encode_exactly(self):
        poses = self.y[[0, 0, 1, 2, 1, 2, 0]]
        ids, w = one_hot(self.y[0], poses)
        np.testing.assert_array_equal(ids, [2, 3])
        np.testing.assert_array_equal(
            (w @ poses[ids].reshape(2, -1)).reshape(poses.shape), poses
        )
        self.assertTrue((w >= 0.0).all() and (w.sum(1) <= 1.0).all())
        ids, w = one_hot(self.y[0], poses[:2])
        self.assertEqual(w.shape, (2, 0))
        with self.assertRaises(ValueError):
            one_hot(self.y[0], np.full_like(poses, np.nan))
