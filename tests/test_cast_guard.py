"""Small non-destructive checks on the material projection."""

from pathlib import Path
import numpy as np
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.shape_guard import separators, preserve, inspect, repair, layered
from harness.surface import body_quads
from harness.space import ASSETS, BODY
from harness.orbit import extended


class Supports(unittest.TestCase):
    def test_signed_gap_in_plane_and_perpendicular(self):
        a = np.array([[0.0, 0.0, 0.0], [0.001, 0, 0], [0, 0.001, 0]])
        f = np.arange(6).reshape(2, 3)
        for offset in [[0.002, 0.0005, 0], [0, 0, 0.001], [0, 0, -0.001]]:
            p = np.vstack([a, a + offset])
            for i, j in [(0, 1), (1, 0)]:
                c, n, sep = separators(p, f, np.array([[i, j]]))
                self.assertEqual(c.shape, (9, 6))
                self.assertTrue(((n * (c @ p)).sum(1) > sep).all())
                self.assertTrue((sep > 0).all())

    def test_independent_detail_stays_removable(self):
        # Two closed shells with a gap. A raised corner intersects its neighbour
        # only when a detail layer is turned on.
        a = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
        cube = np.vstack((a, a + [0, 0, 2]))
        faces = np.array(
            [
                [3, 2, 1, 0],
                [4, 5, 6, 7],
                [0, 1, 5, 4],
                [1, 2, 6, 5],
                [2, 3, 7, 6],
                [3, 0, 4, 7],
            ]
        )
        ref = 0.001 * np.vstack((cube, cube + [0.24, 0.27, 2.1]))
        q = np.vstack((faces, faces + 8))
        add = np.zeros_like(ref)
        add[6, 2] = 0.00023
        self.assertGreater(inspect(ref + add, q, ref)["pairs"], 0)
        fixed, log = layered(ref, q, ref, [add])
        self.assertGreater(log["max_mm"], 0)
        for layer in (fixed, fixed + add):
            self.assertEqual(inspect(layer, q, ref)["pairs"], 0)
        with self.assertRaises(ValueError):
            layered(ref, q, ref, [add[:5]])
        with self.assertRaises(ValueError):
            layered(ref, q, ref + add)
        with self.assertRaises(ValueError):
            layered(ref, q, ref, rounds=0)

    def test_reject_crossing_reference(self):
        p = np.array(
            [[-1, -1, 0], [1, -1, 0], [0, 2, 0], [0, 0, -1], [0, 0, 1], [0, 1, 1.0]]
        )
        with self.assertRaises(ValueError):
            separators(p, np.arange(6).reshape(2, 3), np.array([[0, 1]]))


@unittest.skipUnless((ASSETS / ".git").exists(), "Requires local CC0 data")
class Harness(unittest.TestCase):
    def test_stationary_fixed_point_and_fitted_frame(self):
        s = extended(dict(frame="female", years=35, height=1.70))
        zero = np.zeros(s.n)
        ref = s.geometry(zero, False)[:BODY]
        q = body_quads()
        v, report = preserve(ref, q, ref)
        self.assertEqual(report["active"], 0)
        np.testing.assert_array_equal(v, ref)
        b = zero.copy()
        b[s.names.index("Chest projection")] = 0.3
        b[s.names.index("Foot")] = 0.24
        out, info = repair(
            s.geometry(b)[:BODY], q, s.geometry(zero)[:BODY], lambda: ref
        )
        for k in ("after", "limit"):
            self.assertEqual(info[k]["pairs"], 0)
            self.assertEqual(info[k]["reversed"], 0)
        self.assertEqual(out.shape, ref.shape)
