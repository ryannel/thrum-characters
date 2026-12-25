"""Known cameras, perturbed surfaces and repeated evidence for pose decisions."""

from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from harness.pivot_frame import step
from inspection.head_motion import split, recover, vertical, choose


class HeadMotion(unittest.TestCase):
    def setUp(self):
        self.ref = np.array([0.0, 3.0, 5.0])
        self.camera = Lens(
            np.array([1536, 1920]),
            np.eye(3),
            self.ref,
            6.8,
            np.array([767.5, 959.5]),
            1 / 1450.0,
        )
        p = np.random.default_rng(16).uniform(
            [-75.0, -24.0, -72.0], [75.0, 87.0, 14.0], (320, 3)
        )
        self.p = p
        self.v = step(
            self.camera, self.ref, np.array([1.0, -0.64, 2.0, -3.0, 1.4, -1.7])
        )
        self.q = self.v.project(p)[:, :2]
        self.test = split(self.camera.project(p)[:, :2])

    def test_recovers_feature_without_sample(self):
        r = recover(self.camera, self.ref, self.p, self.q, self.test)
        self.assertLess(r.after[1, 0], 0.02)
        self.assertGreater(r.before[1, 0], 0.6)
        teeth = np.array([[-3.0, -63.0, 22.0], [3.0, -63.0, 22.0]])
        a = r.camera(self.camera).project(teeth)
        self.assertLess(np.abs(a[:, :2] - self.v.project(teeth)[:, :2]).max(), 0.35)

    def test_holdout_cannot_shift_fit(self):
        r = recover(self.camera, self.ref, self.p, self.q, self.test)
        self.q[self.test, 1] += 28.0
        u = recover(self.camera, self.ref, self.p, self.q, self.test)
        np.testing.assert_array_equal(r.delta, u.delta)
        self.assertGreater(u.after[1, 0], 4.0)

    def test_robustness_to_some_bad_tracks(self):
        bad = self.q.copy()
        bad[::12] += [-7, 47]
        u = recover(self.camera, self.ref, self.p, bad, self.test)
        self.assertLess(u.after[1, 0], 0.14)

    def test_disparity_is_directed(self):
        d = Lens(
            self.camera.size,
            Rotation.from_euler("y", 42, degrees=True).as_matrix(),
            self.ref,
            7.2,
            self.camera.center,
            1 / 1550.0,
        )
        x = self.camera.project(self.p)[:, :2]
        q = d.project(self.p)[:, :2]
        np.testing.assert_allclose(vertical(self.camera, d, x, q), 0.0, atol=1.0e-7)
        q[:, 1] += 19.0
        np.testing.assert_allclose(vertical(self.camera, d, x, q), -19.0, atol=1.0e-7)
        with self.assertRaises(ValueError):
            vertical(self.camera, self.camera, x, x)

    def test_insufficient_depth(self):
        self.p[:, 2] = 0.0
        with self.assertRaises(ValueError):
            recover(self.camera, self.ref, self.p, self.q, self.test)

    def test_fold_coverage(self):
        p = self.camera.project(self.p)[:, :2]
        np.testing.assert_array_equal(
            sum(split(p, fold=i).astype(int) for i in range(4)), np.ones(len(p))
        )

    def test_no_regression(self):
        good = np.array([[45, 1.4, 1.8, 0.12, 0.43], [81, 1.28, 1.7, 0.1, 0.38]])
        other = np.array([[10, 6, 9, 1.2, 0.24], [9, 5, 8, 1.1, 0.23]])
        self.assertEqual(choose(good), "unverified")
        self.assertEqual(choose(good, witnesses=other), "corrected")
        self.assertEqual(choose(good[:, [0, 3, 4, 1, 2]]), "regression")
        good[:, 1:3] = [0.06, 0.16]
        self.assertEqual(choose(good), "stationary")
        good[0, 0] = 4.0
        self.assertEqual(choose(good), "insufficient")
        with self.assertRaises(ValueError):
            choose(good[:1])
