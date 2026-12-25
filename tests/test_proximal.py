import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))

import numpy as np
from scipy.spatial.transform import Rotation
from inspection.proximal import Facing, span, interval, projected


class ProximalTest(unittest.TestCase):
    def setUp(self):
        # Left and right planes are 0.125 apart. Height is 3 and depth 2.
        a = np.array([[0, 0, 0], [0, 3, 0], [0, 3, 2], [0, 0, 2]], float)
        self.p = np.vstack([a, a + [0.125, 0, 0]])
        self.t = np.array([[0, 1, 2], [0, 2, 3]])

    def test_invariant_to_pose_and_raster_phase(self):
        Q = Rotation.from_rotvec([0.31, 0.53, -0.42]).as_matrix()
        p = self.p @ Q + [2, 1520, -42]
        a = Facing.locate(p[:4], p[4:], Q[0], Q[1])
        self.assertAlmostEqual(a.clearance, 0.125)
        np.testing.assert_allclose(a.local(p)[0], [-2, 0, -0.0625], atol=1.0e-10)
        for k in (-0.37, 0.19):
            scan = a.scan(p, self.t, self.t + 4, step=0.05, phase=(k, k))
            stats = scan.summary()
            self.assertAlmostEqual(stats["nearest"], 0.125)
            self.assertEqual(stats["bands"]["0.100"]["height"], 0)
            self.assertEqual(stats["bands"]["0.200"]["height"], 3)
            self.assertAlmostEqual(stats["bands"]["0.200"]["area"], 6)

    def test_same_minimum_different_contact(self):
        p = self.p.copy()
        p[4:, 0] += 0.4 * p[4:, 1]
        a = Facing.locate(p[:4], p[4:], [1, 0, 0])
        b = a.scan(p, self.t, self.t + 4).summary()
        self.assertAlmostEqual(b["nearest"], 0.125)
        self.assertAlmostEqual(b["bands"]["0.200"]["height"], 0.2)

    def test_depth_signs_and_invalid_axes(self):
        for x in ([0, 1, 0], [0, 0, 0], [-1, 0, 0], [np.nan, 1, 0]):
            with self.assertRaises(ValueError):
                Facing.locate(self.p[:4], self.p[4:], x)
        a = Facing.locate(self.p[:4], self.p[4:], [1, 0, 0])
        for tri in (self.t + 88, self.t - 10, self.t * 1.0):
            with self.assertRaises(ValueError):
                a.scan(self.p, self.t, tri)
        with self.assertRaises(ValueError):
            a.scan(self.p, self.t + 4, self.t)

    def test_spans_never_connect_holes(self):
        self.assertEqual(span(np.array([1, 1, 0, 1, 1, 1, 0, 1], bool), 0.5), 1.5)
        self.assertEqual(span(np.array([], bool), 0.5), 0)

    def test_intervals(self):
        ids = np.array(
            [
                [-1, -1, 0, 0, 1, 1],
                [-1, -1, 1, 1, 1, 0],
                [0, -1, -1, 1, 0, 0],
                [0, 0, 0, 0, 1, 1],
                [1, 1, 0, 0, -1, -1],
                [-1, 0, 2, 1, 1, 0],
                [-1, 0, -1, 0, 1, 1],
            ]
        )
        gap, rows = interval(ids, -1, 1)
        self.assertEqual(gap.sum(), 2)
        self.assertEqual(rows.tolist(), [True] * 3 + [False] * 4)
        parts = np.where(gap, 8, 5)
        pos = np.zeros_like(gap)
        pos[0, 2] = True
        data = projected(ids, parts, -1, 1, pos, gap & ~pos, 0.2)[2]
        self.assertAlmostEqual(data["positive"], 0.04)
        self.assertAlmostEqual(data["excluded"], 0.04)
        self.assertAlmostEqual(data["part_area"]["8"], 0.08)
        self.assertEqual(data["joined_height"], 0.4)
        self.assertEqual(data["median"], 0.0)
        with self.assertRaises(ValueError):
            projected(ids, parts, -1, 1, pos, pos, 0.2)

    def test_hidden_does_not_mean_touching(self):
        ids = np.zeros((4, 5), int)
        no = ids > 0
        data = projected(ids, ids, 1, 2, no, no, 0.1)[2]
        self.assertEqual(data["rows"], 0)
        self.assertNotIn("median", data)
