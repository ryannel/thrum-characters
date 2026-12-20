"""Two-view range constraints without any anatomy or local mask exceptions."""

from dataclasses import replace
import unittest
import numpy as np
from tests.test_depth_reconcile import fixture
from depth.consensus import conflicting_faces, shared_tangents
from depth.relief import mesh


def plane(unit=1.0):
    p = fixture(unit)
    p.tri = mesh(np.zeros_like(p.grid, "f"), p.mask, p.f)[1]
    p.n[:] = [127, 127, 255]
    return p


class ConsensusTests(unittest.TestCase):
    def test_exact_plane_keeps_every_ray(self):
        for size in (0.5, 1.0, 2.0):
            p = plane(size)
            q = shared_tangents(p, p.q, (p.q, p.tri, p.n))
            np.testing.assert_array_equal(q[:, :2], p.q[:, :2])
            np.testing.assert_allclose(q[:, 2] * p.f.scale, 0.0, atol=np.finfo("f").eps)

    def test_agreeing_directions_reduce_spurious_range_ripple(self):
        p = plane()
        q = p.q.copy()
        q[:, 2] += 0.06 * np.cos(q[:, 0] * 1.5)
        out = shared_tangents(p, q, (q, p.tri, p.n))
        inside = (abs(p.x - 64) < 22) & (abs(p.y - 30) < 16)
        np.testing.assert_array_equal(out[:, :2], p.q[:, :2])
        self.assertLess(np.std(out[inside, 2]), 0.6 * np.std(q[inside, 2]))

    def test_only_a_second_visible_disagreement_can_cut_a_ramp(self):
        p = plane()
        q = p.q.copy()
        q[p.x > 64, 2] = 8.0
        cut = np.zeros(len(p.tri), bool)
        cut[0] = True
        across = np.ptp(q[p.tri, 2], axis=1) > 0
        self.assertTrue(across.any())
        # Both maps agree at the first observation. Never split by slope alone.
        np.testing.assert_array_equal(conflicting_faces(p, q, cut, p.z), cut)
        opposed = np.zeros_like(p.ob.normal)
        opposed[..., 1] = 1.0
        p.ob = replace(p.ob, normal=opposed)
        result = conflicting_faces(p, q, cut, p.z)
        self.assertGreater(result[across].sum(), 0.9 * across.sum())
        np.testing.assert_array_equal(result[~across], cut[~across])
        # Farther than the second depth sample, this edge has no witness.
        np.testing.assert_array_equal(conflicting_faces(p, q, cut, p.z + 100.0), cut)
        p.domain = np.zeros_like(p.domain)
        np.testing.assert_array_equal(conflicting_faces(p, q, cut, p.z), cut)


if __name__ == "__main__":
    unittest.main()
