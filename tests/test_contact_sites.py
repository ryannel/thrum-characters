"""Cross-check dense contact indexing and local correction limits."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from inspection.contacts import Contacts, classify, lineage, sites
from harness.fold_clearance import falloff, local_parting, lower_relief, relax_motion
from swept import contacts


class IndexedPairs(unittest.TestCase):
    def setUp(self):
        self.tri = np.arange(6).reshape(2, 3)
        face = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        self.a = np.vstack([face, face + [0.1, 0.1, 1.0]])
        self.b = np.vstack([face, face + [0.1, 0.1, -1.0]])

    def test_swept_hit_between_clear_endpoints(self):
        with Contacts(self.a, self.tri) as tree:
            self.assertEqual(len(tree.pairs(self.a)), 0)
            self.assertEqual(len(tree.pairs(self.b)), 0)
            np.testing.assert_array_equal(tree.pairs(self.a, self.b), [[0, 1]])
            np.testing.assert_array_equal(tree.pairs(self.b, self.a), [[0, 1]])
        tree.close()
        with self.assertRaises(ValueError):
            tree.pairs(self.a)

    def test_shared_vertices_excluded_and_topology_is_owned(self):
        t = self.tri.copy()
        t[1, 2] = 0
        with Contacts(self.a, t) as tree:
            t[:] = self.tri
            self.assertEqual(len(tree.pairs(self.a, self.b)), 0)

    def test_check_indices_positions_limits(self):
        for t in (
            self.tri + 1,
            self.tri - 1,
            self.tri.astype(float),
            [[0, 1, 1]],
            [[2, 1]],
        ):
            with self.assertRaises(ValueError):
                Contacts(self.a, t)
        with Contacts(self.a, self.tri) as tree:
            with self.assertRaises(ValueError):
                tree.pairs(self.a[:-1])
            with self.assertRaises(ValueError):
                tree.pairs(self.b * np.nan)
            with self.assertRaises(ValueError):
                tree.pairs(self.a, max_pairs=0)

    def test_pair_identity_and_limit(self):
        # 34 coplanar faces with distinct indices exercise buffer growth.
        v = np.tile(self.a[:3], (34, 1))
        tri = np.arange(len(v)).reshape(-1, 3)
        with Contacts(v, tri) as tree:
            p = tree.pairs(v)
            np.testing.assert_array_equal(p, np.stack(np.triu_indices(34, 1), axis=1))
            self.assertEqual(len(tree.pairs(v, max_pairs=len(p))), len(p))
            with self.assertRaises(OverflowError):
                tree.pairs(v, max_pairs=len(p) - 1)

    def test_compare_to_separate_swept_traversal(self):
        r = np.random.default_rng(42)
        for m in [5, 13, 28, 63]:
            t = np.arange(m * 3).reshape(-1, 3)
            x = r.normal(size=(4, m * 3, 3))
            pairs = [(0, 0), (0, 1), (1, 3), (3, 3)]
            mask = contacts(x, t, pairs)
            with Contacts(x[0], t) as tree:
                for j, (s, d) in enumerate(pairs):
                    b = tree.pairs(x[s], x[d])
                    hits = np.zeros(m, bool)
                    hits[b] = True
                    np.testing.assert_array_equal(mask[j], hits)
                    self.assertTrue(np.all(b[:, 0] < b[:, 1]))
                    self.assertEqual(len(b), len(np.unique(b, axis=0)))

    def test_region_ownership(self):
        tags = np.array([0, 2, 1, 4, 6, 0, 5])
        pairs = np.array([[1, 2], [3, 4], [0, 5], [5, 0], [5, 3], [4, 6]])
        tri = np.arange(len(tags) * 3).reshape(-1, 3)
        v = np.arange(len(tri) * 9).reshape(-1, 3).astype(float)
        owner = np.array([0, -1, -1, -1, -1, 1, -1])
        table, bad, dropped = sites(
            owner, tri, tags, v, v + 1, pairs, ["brow", "lining"]
        )
        self.assertEqual(dropped, 2)
        self.assertEqual(len(table), 3)
        self.assertEqual(table["brow-0__lining-1"]["pairs"], 2)
        np.testing.assert_array_equal(bad, pairs[2:])
        skin = table["brow-0__lining-1"]
        np.testing.assert_allclose(np.asarray(skin["posed_mm"]) - skin["neutral_mm"], 1)
        with self.assertRaises(ValueError):
            sites(owner, tri, tags, v, v, pairs, ["brow"])
        with self.assertRaises(ValueError):
            classify(tags, np.array([[-1, 1]]))

    def test_subdivision_lineage_must_survive(self):
        parent = np.tile([1, 0], 4)
        ids = np.roll(np.arange(8).repeat(2), 3)
        np.testing.assert_array_equal(lineage(parent, ids, 2, 1), parent[ids])
        for tags, who in [
            (parent, ids[1:]),
            (parent, ids + 1),
            (parent * 0, ids),
            (parent - 1, ids),
        ]:
            with self.assertRaises(ValueError):
                lineage(tags, who, 2, 1)

    def test_separate_small_pinch_reject_deep(self):
        p = (self.a + self.b) * 0.5
        p[3, 2] = -0.005
        p[4:, 2] = 0.04
        index = np.arange(6)[::-1]
        delta = local_parting(p, self.tri, np.array([[0, 1]]), index, 6)
        self.assertLess(np.linalg.norm(delta, axis=1).max(), 0.03)
        with Contacts(p, self.tri) as tree:
            self.assertEqual(len(tree.pairs(p)), 1)
            self.assertEqual(len(tree.pairs(p + delta[index])), 0)
        p[3:, 2] *= 70
        with self.assertRaises(ValueError):
            local_parting(p, self.tri, np.array([[0, 1]]), index, 6)


class LocalGain(unittest.TestCase):
    def setUp(self):
        a, b = np.mgrid[:8, :9]
        self.q = np.stack(
            [a * 10 + b, a * 10 + b + 1, a * 10 + b + 11, a * 10 + b + 10], axis=-1
        ).reshape(-1, 4)

    def test_no_distant_modification(self):
        raw = np.ones(90, dtype=np.float32)
        m = lower_relief(self.q, [0], raw)
        self.assertAlmostEqual(m[0], 0.61)
        self.assertGreater(m[2], m[0])
        self.assertLess(m[3], 1.0)
        self.assertEqual(m[4], 1.0)
        np.testing.assert_allclose(raw, 1.0)
        self.assertTrue(np.all(lower_relief(self.q, [0], m) <= m))
        for f in [[-1], [], [1.4], [72]]:
            with self.assertRaises(ValueError):
                falloff(self.q, f)

    def test_tangent_recovery_follows_rigid_motion(self):
        from harness.fold_clearance import recover_tangent

        idx = np.arange(90)
        p = np.stack([idx % 10, idx // 10, 0.04 * (idx % 10) ** 2], axis=1)
        moved = p[:, [1, 2, 0]] + [0.5, 2.0, -3.1]
        d = recover_tangent(self.q, [0, 4], idx, p, moved)
        np.testing.assert_allclose(d, 0.0, atol=1.0e-12)
        crush = moved * [1.0, 1.0, 0.04]
        delta = recover_tangent(self.q, [0], idx, p, crush)
        self.assertGreater(
            np.linalg.norm((crush + delta)[0] - (crush + delta)[1]), 0.95
        )
        np.testing.assert_allclose(delta[-1], 0.0)
        with self.assertRaises(ValueError):
            recover_tangent(self.q, [0], idx, p, np.zeros_like(moved))

    def test_translation_invariant_and_requires_support(self):
        idx = np.arange(90)
        d = np.zeros((90, 3))
        d[0] = [1, 2, 3]
        a = relax_motion(self.q, [0], idx, d)
        b = relax_motion(self.q, [0], idx, d + [44, -1, 7])
        np.testing.assert_allclose(a, b, atol=1.0e-10)
        np.testing.assert_allclose(a[0], [-1, -2, -3])
        self.assertEqual(a[-1, 0], 0.0)
        with self.assertRaises(ValueError):
            relax_motion(self.q, [0], idx[1:], d[1:])
