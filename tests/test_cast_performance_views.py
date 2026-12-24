"""Directional performance constraints and passive lip travel. No captures."""

import sys
import unittest
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(root / p)
    for p in ("proof/100-cast", "proof/83-body", "proof/98-sculpt", "pipeline")
]

from harness.stage import Lens
from harness.performance_views import Measurement, spatial, stiffen
from harness.profile_samples import outline
from harness.labial_window import dark_opening
from harness.lip_arc import floor, fit


def lens():
    return Lens(
        np.array([320, 256]),
        np.eye(3),
        np.zeros(3),
        1.7,
        np.array([141.0, 124.0]),
        0.003,
    )


class Angles(unittest.TestCase):
    def test_perspective_oblique_edge(self):
        cam = lens()
        v = np.array([[21.0, -12.0, 10.0], [34.0, 23.0, -170.0], [-60.0, 0.0, 0.0]])
        edges = np.array([[1, 0]])
        p = cam.project(v)
        rows = p[1, 1] + np.array([0.3, 0.16, 0.71, 1.5]) * (p[0, 1] - p[1, 1])
        for sign in (-1, 1):
            x, q = outline(v, edges, cam, rows, sign)
            self.assertTrue(np.isnan(x[-1]))
            projected = cam.project(q[:-1])
            np.testing.assert_allclose(projected[:, 1], rows[:-1], atol=1.0e-6)
            np.testing.assert_allclose(
                projected[:, 0] if sign > 0 else 319 - projected[:, 0], x[:-1]
            )
            np.testing.assert_allclose(
                np.cross(q[:-1] - v[0], v[1] - v[0]), 0, atol=1.0e-9
            )

    def test_front_cannot_invent_depth(self):
        a = np.zeros((2, 3))
        x = spatial(
            a,
            np.eye(3)[:2],
            np.array([1.0, 2.0]),
            np.ones(2),
            np.zeros((1, 3)),
            prior=0.0001,
        )
        np.testing.assert_allclose(x, [[1.0, 2.0, 0.0]], atol=0.001)
        axes = np.vstack([np.eye(3)[:2], [0.6, 0.0, 0.8]])
        ref = np.array([1.0, 2.0, -3.0])
        y = spatial(
            np.zeros((3, 3)),
            axes,
            axes @ ref,
            np.ones(3),
            np.zeros((1, 3)),
            prior=0.0001,
        )
        np.testing.assert_allclose(y[0], ref, atol=0.001)

    def test_outlier_bounded(self):
        axes = np.tile([0.0, 0.0, 1.0], (8, 1))
        z = spatial(
            np.zeros((8, 3)),
            axes,
            np.r_[np.ones(7), 37.0],
            np.ones(8),
            np.zeros((1, 3)),
            huber=0.5,
            iterations=9,
        )
        self.assertLess(abs(z[0, 2] - 1.0), 0.11)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Measurement(lens(), 0.4, np.zeros((478, 3)))
        with self.assertRaises(ValueError):
            Measurement(lens(), 0.0, np.zeros((478, 2)))
        with self.assertRaises(ValueError):
            spatial(
                np.zeros((1, 3)),
                np.ones((1, 3)),
                np.ones(1),
                np.zeros(1),
                np.zeros((4, 3)),
            )

    def test_coupled_patch(self):
        p = np.array([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0], [99.0, 0.0, 0.0]])
        shift = p.copy()
        q = stiffen(p, shift, np.array([0, 1]))
        self.assertLess(np.linalg.norm(q[0] - q[1]), 0.01)
        np.testing.assert_array_equal(q[-1], p[-1])


class Margins(unittest.TestCase):
    def test_smaller_opening_than_mouth(self):
        y, x = np.mgrid[:256, :320]
        ma = np.full((478, 2), 128.0)
        ma[[61, 291], 0] = [48.0, 208.0]
        ma[[13, 14], 1] = [118.0, 138.0]
        rgb = np.full((256, 320, 3), 150, dtype=np.uint8)
        self.assertIsNone(dark_opening(rgb, np.eye(2, 3), ma, 0.2))
        rgb[((x - 128.0) / 32.0) ** 2 + ((y - 128.0) / 11.0) ** 2 <= 1] = 8
        window = dark_opening(rgb, np.eye(2, 3), ma, 0.2)
        self.assertAlmostEqual(window.width, 12.8, delta=0.45)
        self.assertAlmostEqual(window.height, 4.4, delta=0.32)
        self.assertLess(window.relative, 0.43)
        ma[14, 1] = ma[13, 1]
        self.assertIsNone(dark_opening(rgb, np.eye(2, 3), ma, 0.2))

    def test_fit_does_not_change_endpoints(self):
        def clear(v):
            x, y = v
            return y >= 0.25 * 4 * x * (1 - x) - 1.0e-7

        r, e = fit(
            {None: np.zeros(2), "a": np.array([1.0, 0.0])}, np.array([0.0, 1.0]), clear
        )
        self.assertGreaterEqual(r["a"], 0.25)
        self.assertLess(r["a"], 0.36)
        self.assertTrue(e)
        with self.assertRaises(ValueError):
            fit({None: np.zeros(2), "a": np.array([0.5, 0.0])}, np.ones(2), clear)

    def test_joint_floor_and_rest(self):
        gains = floor(["a", "b", "c"], {("a", None): 0.3, ("b", "a"): 0.5})
        np.testing.assert_allclose(list(gains.values()), [0.3, 0.2, 0.0], atol=1.0e-6)
        with self.assertRaises(ValueError):
            floor(["a"], {("a", "a"): 1.0})


if __name__ == "__main__":
    unittest.main()
