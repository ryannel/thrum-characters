from pathlib import Path
import sys
import unittest
import numpy as np
from scipy import sparse
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from harness.sampled_cut import sampled_cut, buccal_witness, clear_neighbors
from harness.contour_fit import cuts


class SampledCut(unittest.TestCase):
    def setUp(self):
        a = np.array([[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]])
        self.p = np.vstack([a + [0.0, 0.0, 1.0], a])
        self.tri = np.arange(6).reshape(2, 3)
        self.pairs = np.array([[0, 1]])
        self.stencil = sparse.eye(3, format="csr")

    def test_equivalent_on_clear_parent(self):
        w = [0.4, 0.15]
        got = sampled_cut(
            self.p, self.p, self.tri, self.pairs, self.stencil, w, margin=0.1
        )
        want = cuts(self.p, self.tri, self.pairs, self.stencil, margin=0.1).combination(
            w
        )
        np.testing.assert_allclose(got.rows.toarray(), want.rows.toarray())
        np.testing.assert_allclose(got.floor, want.floor)

    def test_known_bone_advance_is_subtracted(self):
        d = self.p.copy()
        d[3:, 2] += 1.25
        got = sampled_cut(
            self.p, d, self.tri, self.pairs, self.stencil, [1.0, 0.5], margin=0.1
        )
        x = np.tile([0.0, 0.0, 0.24], 6).ravel()
        self.assertTrue(np.all(got.rows @ x >= got.floor))
        self.assertTrue(np.all(got.rows @ (x * 0.90) < got.floor))
        with self.assertRaises(ValueError):
            sampled_cut(self.p, d, self.tri, self.pairs, self.stencil, [0.0])
        with self.assertRaises(ValueError):
            sampled_cut(self.p, d, self.tri, self.pairs, self.stencil * 0.0, [1.0])

    def test_side_is_constrained(self):
        v = self.p.copy()
        v[3:, 2] = 1.0
        with self.assertRaises(ValueError):
            sampled_cut(v, v, self.tri, self.pairs, self.stencil, [1.0])
        arch = SimpleNamespace(side=np.array([0, -1]), part=np.array([0, 4]))
        ref = buccal_witness(v, self.tri, arch, self.pairs, step=0.5)
        np.testing.assert_array_equal(ref[3:], v[3:])
        np.testing.assert_array_less(v[:3, 2], ref[:3, 2])
        sampled_cut(ref, v, self.tri, self.pairs, self.stencil, [1.0])
        arch.side[0] = 1
        with self.assertRaises(ValueError):
            buccal_witness(v, self.tri, arch, self.pairs)

    def test_nearest_control_is_diagnostic(self):
        states = [("a", {}), ("b", {"x": 0.3}), ("c", {"x": 0.4}), ("d", {"x": 0.7})]
        self.assertEqual(clear_neighbors(states, ["b", "c"]), {1: 0, 2: 3})
        with self.assertRaises(ValueError):
            clear_neighbors(states, ["bad"])
        with self.assertRaises(ValueError):
            clear_neighbors(states, dict(states))
