"""Synthetic tests of crop combination, camera gauge and frozen inputs."""

import unittest
from pathlib import Path
import sys
import tempfile
import numpy as np
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/98-sculpt"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import unit
from harness.tiles import SensorSum, residual, norm_fit, range_fit, range_reliability
from tiles import boxes, replay, write, digest
from local_models import files


class Tiles(unittest.TestCase):
    def setUp(self):
        self.target = np.zeros((120, 100, 3), dtype="f")
        self.target[:, :, 2] = 1.0
        self.mask = np.ones((120, 100), bool)

    def test_tilt_suppression(self):
        n = self.target
        local = unit(n + [0.07, -0.04, 0])
        offset, w = residual(n, local, local, self.mask, 0.0006)
        np.testing.assert_allclose(offset, 0, atol=2e-6)
        self.assertAlmostEqual(w[60, 50], 1.0, places=5)
        self.assertFalse(np.any(w[0]))

    def test_local_band_and_opaque_area(self):
        mask = self.mask.copy()
        mask[:, :28] = False
        n = self.target
        a = n.copy()
        a[49:71, 43:57, 0] += 0.09
        a = unit(a)
        delta, w = residual(n, a, a, mask, 0.0006)
        self.assertGreater(delta[60, 50, 0], 0.07)
        self.assertFalse(np.any(w[:, :28]))
        conflict = residual(n, a, unit(n - [0.12, 0, 0]), mask, 0.0006)[1]
        self.assertLess(conflict[60, 50], w[60, 50] * 0.2)
        a[:, :28] = [1, 0, 0]
        updated = residual(n, a, a, mask, 0.0006)[0]
        np.testing.assert_array_equal(delta, updated)
        with self.assertRaises(ValueError):
            residual(n, a, a, mask, 0)

    def test_one_vote_per_camera(self):
        accumulator = SensorSum.empty(2)
        x = np.array([[0, 0, 1.0], [0, 0, 1.0]])
        for i in range(8):
            accumulator.accumulate(
                np.array([1]), np.array([[0.2, 0, 0]]), np.array([0.56])
            )
            if i == 0:
                first = accumulator.transfer(x)
        np.testing.assert_allclose(first, accumulator.transfer(x))
        np.testing.assert_allclose(first[0], x[0])
        np.testing.assert_allclose(first[1], unit(np.array([0.112, 0.0, 1.0])))
        good = norm_fit(x, x, np.array([0.1, 1]), np.ones(2))
        np.testing.assert_allclose(good, [0, 1])
        np.testing.assert_array_equal(norm_fit(-x, x, np.ones(2), np.ones(2)), 0.0)

    def test_gauge_and_missing(self):
        y, x = np.indices((120, 130), dtype="f")
        z = 0.09 * np.sin(x * 0.06) + 0.038 * np.cos(y * 0.18)
        a = 1.6 - z * 1.25
        b = 1.91 - z * 0.9
        b[50:58, 42:57] = 0.0
        b[34:36, 12:44] += 0.2
        w = np.ones_like(a)
        target, score, (c0, c1) = range_reliability(a, b, z, w, 0.001)
        self.assertLess(abs(c0["scale"] - 0.8), 0.002)
        self.assertLess(abs(c1["scale"] - 1 / 0.9), 0.003)
        self.assertTrue(np.all(score[50:58, 42:57] == 0))
        self.assertTrue(np.all(score[34:36, 12:44] == 0))
        self.assertLess(np.median(abs(target[score > 0.5] - z[score > 0.5])), 0.0002)
        with self.assertRaises(ValueError):
            range_fit(a, z, w * 0, 0.001)

    def test_pose_crop_scale_and_clip(self):
        a = np.zeros((1023, 682), bool)
        a[34:980, 200:482] = 1
        p = np.zeros((63, 3))
        p[7] = [2, 14, 1]
        p[8] = [670, 930, 1]
        r = boxes(dict(mask=a, pose=p), [5632, 8448])
        self.assertEqual(r["control"], [1295, 1140, 4337, 5196])
        for part, (x, y, u, v) in r.items():
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(u, 5632)
            self.assertLessEqual(v, 8448)
            self.assertEqual(4 * (u - x), 3 * (v - y), part)

    def test_cache_integrity(self):
        with tempfile.TemporaryDirectory() as home:
            p = Path(home) / "sensor.npz"
            with self.assertRaises(FileNotFoundError):
                replay(p, {})
            np.savez(p, x=np.array([1, 2]))
            write(
                p.with_suffix(".json"), dict(inputs=dict(source="a"), sha256=digest(p))
            )
            self.assertIn("inputs", replay(p, dict(source="a")))
            with self.assertRaises(ValueError):
                replay(p, dict(source="b"))
            np.savez(p, x=np.array([2, 3]))
            with self.assertRaises(ValueError):
                replay(p, dict(source="a"))
        with patch.dict("os.environ", {"THRUM_OFFLINE": "1"}):
            with self.assertRaises(ValueError):
                files("normal", fetch=True)
