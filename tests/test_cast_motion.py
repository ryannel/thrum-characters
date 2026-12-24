"""Neutral surface integrity and evidence-local matching."""

import unittest
from pathlib import Path
import sys
import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

from harness.motion_guard import restore, Site, coupled_site
from harness.profile_anchor import elastic_shift, register, consensus


class Profile(unittest.TestCase):
    def test_recover_shift_not_broad_lighting(self):
        y, x = np.mgrid[-130:130, -130:130] * 0.0006
        g = np.exp(-((x / 0.012) ** 2 + (y / 0.024) ** 2))
        pred = np.stack((g * np.sin(x / 0.004), g * np.cos(y / 0.005), 1 + 0.0 * x), -1)
        for dx, dy in [(20, -8), (57, 18), (-45, 6)]:
            observed = np.roll(pred, [dy, dx], axis=(0, 1)) + np.array(
                [0.18, 0.08, 0.05]
            )
            off, size, quality = register(pred, observed, [130, 130], 0.0006)
            np.testing.assert_allclose(off, [dx, dy], atol=1.0)
            self.assertGreater(quality, 0.69)
            self.assertAlmostEqual(size, 1.0, delta=0.06)
        off, scale, confidence = register(pred, np.ones_like(pred), [130, 130], 0.0006)
        np.testing.assert_array_equal(off, 0)
        self.assertEqual(confidence, 0.0)
        with self.assertRaises(ValueError):
            register(pred, pred[1:], [0, 0], 0.0006)

    def test_separate_profiles(self):
        rows = dict(
            left=dict(mm=[2.0, -30.0], corr=0.74, scale=1.1),
            right=dict(mm=[4.0, -20.0], corr=0.74, scale=1.2),
        )
        adjusted = consensus(rows)
        self.assertLess(float(np.ptp([r["mm"][1] for r in adjusted.values()])), 4)
        self.assertEqual(rows["left"]["mm"], [2.0, -30.0])
        c = np.array([0.071, 1.56, 0.058])
        off = np.array([0.0, 0.004, -0.023])
        points = np.stack((c, c - [0.142, 0, 0], c - [0, 1, 0]))
        warped = elastic_shift(points, c, off, 1.15)
        np.testing.assert_array_equal(warped[1:], points[1:])
        np.testing.assert_allclose(warped[0], c + off)
        with self.assertRaises(ValueError):
            elastic_shift(points, c, off * 3, 1.0)


class Motion(unittest.TestCase):
    def test_joint_control_and_fixed_neighbour(self):
        a = np.array([[-1, -1, 0], [1, -1, 0], [0, 2, 0]], float)
        rest = np.vstack((a + [0.0, 0.0, 0.23], a))
        A = sparse.vstack((sparse.eye(3), sparse.csr_matrix((3, 3))), format="csr")
        site = Site(rest, A, np.arange(6).reshape(2, 3))
        d = np.zeros((3, 3))
        d[0, 2] = -0.46
        result, report = restore([site], d)
        self.assertGreater(report["pairs"][0], 0)
        self.assertEqual(report["pairs"][-1], 0)
        self.assertTrue(np.all((rest + A @ result)[:3, 2] > 0))
        np.testing.assert_array_equal(d[0], [0.0, 0.0, -0.46])
        quiet, safe = restore([site], d * 0.05)
        np.testing.assert_array_equal(quiet, d * 0.05)
        with self.assertRaises(ValueError):
            restore([site], d, maximum=0.001)
        with self.assertRaises(ValueError):
            restore([site], d[:2])
        with self.assertRaises(ValueError):
            restore([site], d, times=(0, 1))

    def test_coupled_measured_pose(self):
        a = np.array([[-1, -1, 0], [1, -1, 0], [0, 2, 0]], float)
        rest = np.vstack((a + [0.0, 0.0, 0.23], a))
        A = sparse.vstack((sparse.eye(3), sparse.csr_matrix((3, 3))), format="csr")
        site = Site(rest, A, np.arange(6).reshape(2, 3))
        bias = np.zeros_like(rest)
        bias[0, 2] = -0.46
        joint = coupled_site(site, [0.5, 1, 0], bias)
        d, report = restore([joint], np.zeros((9, 3)))
        self.assertGreater(report["pairs"][0], 0)
        self.assertEqual(report["pairs"][-1], 0)
        np.testing.assert_allclose(d[:3] * 2, d[3:6], atol=5e-7)
        np.testing.assert_array_equal(d[6:], 0)
        self.assertGreater((rest + bias + joint.operator @ d)[0, 2], 0)
        with self.assertRaises(ValueError):
            coupled_site(site, [0.0, 0.0], bias)
        with self.assertRaises(ValueError):
            restore([coupled_site(site, [1.0], bias[:-1])], d[:3])

    def test_bad_origin(self):
        p = np.array(
            [[-1, -1, 0], [1, -1, 0], [0, 2, 0], [0, 0, -1], [0, 0, 1], [0, 1, 1]],
            float,
        )
        site = Site(p, sparse.eye(6, format="csr"), np.arange(6).reshape(2, 3))
        with self.assertRaises(ValueError):
            restore([site], np.zeros_like(p))
