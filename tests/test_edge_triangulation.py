from pathlib import Path
import sys
import unittest
from scipy.spatial.transform import Rotation
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.stage import Lens
from inspection.incisal_edge import Edge
from inspection.edge_triangulation import Plane, cross, segments, agreement


def view(angle, affine=None):
    if affine is None:
        affine = np.eye(2, 3, dtype=float)
    return Plane(
        Lens(
            np.array([1152, 1536]),
            Rotation.from_rotvec([angle, 0.015, 0.0]).as_matrix(),
            np.array([2.0, -27.0, 44.0]),
            5.0,
            np.array([490.0, 525.0]),
            0.0011,
        ),
        affine,
    )


class Curves(unittest.TestCase):
    def setUp(self):
        self.a = view(0.0)
        self.b = view(0.58, np.array([[1.5, -0.05, 36.0], [0.05, 1.5, -21.0]]))
        self.c = view(-0.2)
        x = np.linspace(-10.0, 10.0, 151)
        self.x = np.c_[x, 2 * np.sin(x * 0.48), 4.0 - x**2 * 0.07]
        self.anchor = np.zeros(3)
        self.p = self.a.project(self.x)
        self.q = self.b.project(self.x)

    def test_exact_crossing_reprojects_to_a_third_view(self):
        z = cross(self.a, self.b, self.p, [self.q], self.anchor, 20.0)
        np.testing.assert_array_equal(z.index, np.arange(len(self.x)))
        np.testing.assert_allclose(z.world, self.x, atol=1.0e-7)
        np.testing.assert_allclose(
            self.c.project(z.world), self.c.project(self.x), atol=1.0e-7
        )
        self.assertTrue((z.hits == 1).all())

    def test_missing_support_kept_missing(self):
        z = cross(
            self.a, self.b, self.p, [self.q[:10], self.q[-10:]], self.anchor, 20.0
        )
        self.assertEqual(len(z.world), 20)
        self.assertTrue((z.hits[10:-10] == 0).all())
        self.assertEqual(
            cross(self.a, self.b, self.p, [], self.anchor, 20.0).world.shape, (0, 3)
        )
        self.assertEqual(
            cross(self.a, self.a, self.p, [self.p], self.anchor, 20.0).index.size, 0
        )
        self.assertFalse(
            cross(self.a, self.b, self.p, [self.q], self.anchor, 0.1).index.size
        )

    def test_ambiguity_and_parallax(self):
        z = cross(
            self.a, self.b, self.p, [self.q, self.q + [0.0, 2.0]], self.anchor, 20.0
        )
        self.assertTrue((z.hits[2:-2] == 2).all())
        self.assertLessEqual(len(z.index), 2)
        z = cross(
            self.a, self.b, self.p, [self.q], self.anchor, 20.0, minimum_rate=100.0
        )
        self.assertEqual(len(z.index), 0)
        self.assertEqual(len(z.hits), len(self.p))

    def test_bounds_and_degenerate_inputs(self):
        with self.assertRaises(ValueError):
            view(0.4, np.zeros((2, 3)))
        for args in [
            (self.p, [self.q], np.zeros(2), 18.0),
            (self.p, [[self.q[0], self.q[0]]], self.anchor, 4.0),
            (self.p, [self.q], self.anchor, -1.0),
            (self.p[:0], [self.q], self.anchor, 9.0),
        ]:
            with self.assertRaises(ValueError):
                cross(self.a, self.b, *args)

    def test_two_separate_edge_runs(self):
        y = np.r_[np.zeros(15), np.full(15, 35.0)]
        x = Edge(y, np.ones(30, bool))
        runs = segments([x, x])
        self.assertEqual(list(map(len, runs)), [15, 15])
        y2 = y.copy()
        y2[15:] += 5.0
        self.assertEqual(len(segments([x, Edge(y2, x.valid)])), 1)

    def test_nearest_height_and_coverage(self):
        p = np.array([[7.0, 13.0], [7.0, 31.0], [9.0, 22.0]])
        q = np.array([[6.0, 11.0], [7.0, 32.0], [10.0, 22.0], [20.0, 50.0]])
        np.testing.assert_allclose(
            agreement(p, q, 0.5, allowance=0.51), [1.0, -0.5, 0.0, np.nan]
        )
        self.assertTrue(np.isnan(agreement(p[:0], q, 0.25)).all())
        with self.assertRaises(ValueError):
            agreement(p, q, 0.0)
