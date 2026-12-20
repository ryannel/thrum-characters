"""Cross-camera support is measured on source silhouettes alone."""

from pathlib import Path
import sys
import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT / "pipeline"),
    str(ROOT / "proof/80-surface"),
    str(ROOT / ".cache/surface80/deps"),
]
from depth.section import Sensor
from depth.camera import Camera
from outline_probe import evaluate, prepare, project_grid, search


class TestOutlineWitnesses(unittest.TestCase):
    def setUp(self):
        self.domain = np.zeros((43, 43), bool)
        self.domain[10:31, 10:31] = True
        self.front = prepare("A", Camera(np.eye(3), 1.0, [20, 20, 3]), self.domain)
        self.side = prepare(
            "B",
            Camera(
                Rotation.from_euler("y", 90, degrees=True).as_matrix(),
                1.0,
                [20, 20, -7],
            ),
            self.domain,
        )

    def test_grid_matches_native_cameras(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(27, 3))
        slope = rng.normal(size=(27, 3))
        z = rng.uniform(-2, 2, size=(27, 9))
        r = Rotation.from_euler("xyz", [-0.7, 0.3, 0.2]).as_matrix()
        for c in [
            self.front.camera,
            self.side.camera,
            *[
                Sensor(r, 2.1, [7.0, 14.0, 3.0], [12.0, 21.0], k, 0.941)
                for k in (0.0, 0.04)
            ],
        ]:
            x, y = project_grid(c, points, slope, z)
            truth = c.project(points[:, None, :] + z[:, :, None] * slope[:, None, :])
            np.testing.assert_allclose(
                np.stack([x, y], axis=-1), truth[:, :, :2], rtol=2e-6, atol=2e-6
            )

    def test_clean_cube_then_inconsistent_label(self):
        pair = [self.front, self.side]
        for row in evaluate(pair, 10.0, step=1):
            self.assertEqual((row["outside"], row["emptyConvex"]), (0, 0))
            self.assertEqual(row["rays"], 80)
        wall = replace(
            self.side, camera=replace(self.side.camera, offset=[20.0, 26.0, -7.0])
        )
        for row in evaluate([self.front, wall], 10.0, step=1):
            self.assertEqual((row["outside"], row["emptyConvex"]), (31, 31))
            self.assertAlmostEqual(row["peakMm"], 5.5, delta=0.03)
            self.assertEqual(row["atFiveMm"], 21)

    def test_nonconvex_hole_and_unobservable_depth(self):
        wall = self.domain.copy()
        wall[15:26, 15:26] = False
        second = prepare("C", self.front.camera, wall)
        # One ray lies inside both convex bounds but cannot hit both masks.
        p = [[20, 20], [10, 10]]
        loss, _, _ = search(self.front, p, [second], np.zeros(3), 20.0)
        self.assertAlmostEqual(loss[0], 5.5, delta=0.03)
        self.assertLess(loss[1], 0.0)
        rows = list(evaluate([second, self.front], 10.0, step=1))
        self.assertEqual(rows[0]["emptyConvex"], 0)
        self.assertGreater(rows[0]["rays"], rows[1]["rays"])
        self.assertTrue(all(x["nearEnd"] for x in rows))

    def test_invalid_support(self):
        with self.assertRaises(ValueError):
            prepare("D", self.front.camera, np.zeros_like(self.domain))
        with self.assertRaises(ValueError):
            list(evaluate([self.front, self.front], 10.0))
        with self.assertRaises(ValueError):
            search(
                self.front, self.front.path, [self.side], np.zeros(3), 10.0, samples=1
            )
        behind = Sensor(np.eye(3), 1.0, [20, 20, 0], [20, 20], 0.1, 1.0)
        with self.assertRaisesRegex(ValueError, "positive"):
            search(
                self.front,
                [[20, 20]],
                [replace(self.side, camera=behind)],
                np.array([0, 0, 50.0]),
                5.0,
            )
